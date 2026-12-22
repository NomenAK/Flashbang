#pragma once
// File IO without memory mapping: positional reads (and whole-file writes) from any thread, optionally bypassing the
// OS file cache (`direct`: FILE_FLAG_NO_BUFFERING / O_DIRECT; offsets, sizes and buffers 4 KiB aligned through a
// per-thread bounce buffer). And the DRAM caches in front of it: an LRU of blobs (experts, KV snapshots) and an LRU of
// fixed-size rows (the n-gram table).
#include "../src/std.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "heap.h"
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace fio {
constexpr size_t AL = 4096;   // direct IO alignment
constexpr size_t IO_CH = 8u << 20;

// Linux: an explicit local placement (first touch) for [p, p + n), which automatic NUMA balancing leaves alone. Without
// a policy it unmaps pages to sample their accesses and migrates them (2 MB huge pages too) toward the readers: random
// reads from both sockets (the n-gram table, an expert another domain helps with) then fault and ping-pong
inline void mem_local(void* p, size_t n) {
#ifndef _WIN32
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095;
    const uintptr_t e = ((uintptr_t)p + n + 4095) & ~(uintptr_t)4095;
    syscall(SYS_mbind, a, e - a, 4 /* MPOL_LOCAL */, nullptr, 0, 0);
#endif
}

struct Aligned {   // a 4 KiB aligned byte buffer
    uint8_t* p = nullptr;
    size_t n = 0;
    Aligned() = default;
    Aligned(const Aligned&) = delete;
    ~Aligned() { release(); }

    void release() {
        heap::release(p);
        p = nullptr;
        n = 0;
    }

    // at least m bytes (the contents are lost when it grows)
    uint8_t* get(size_t m) {
        if (m <= n)
            return p;

        release();
        n = (m + AL - 1) / AL * AL;
        p = (uint8_t*)heap::allocate(n, AL);
        return p;
    }
};

#ifdef _WIN32
struct Event {
    HANDLE h = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    Event() = default;
    Event(const Event&) = delete;
    ~Event() {
        if (h)
            CloseHandle(h);
    }
};
#endif

// Opened on its first read; ZIP tensors share one file.
struct File {
    string path;
    size_t size = 0;
    mutable bool direct = false;
    mutable std::once_flag once;
#ifdef _WIN32
    mutable HANDLE h = INVALID_HANDLE_VALUE;
#else
    mutable int fd = -1;
#endif
    File() = default;
    File(const File&) = delete;
    ~File() { close(); }

    // the file at p (not opened yet); false if it does not exist
    bool init(const string& p, bool dir) {
        path = p;
        direct = dir;
        std::error_code ec;
        size = (size_t)std::filesystem::file_size(p, ec);
        return !ec;
    }

    void open() const {
#ifdef _WIN32
        h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS), nullptr);
#else
        fd = direct ? ::open(path.c_str(), O_RDONLY | O_DIRECT) : -1;
        if (fd < 0) {   // O_DIRECT varies by filesystem (ZFS)
            direct = false;
            fd = ::open(path.c_str(), O_RDONLY);
        }
#endif
    }

    void close() {
#ifdef _WIN32
        if (h != INVALID_HANDLE_VALUE)
            CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
#else
        if (fd >= 0)
            ::close(fd);
        fd = -1;
#endif
    }

    // n bytes at off into dst (any alignment); false on a short read
    bool read(size_t off, size_t n, void* dst) const {
        heap::Scope scope(heap::IO);
        if (off > size || n > size - off)
            return false;

        if (!n)
            return true;

        std::call_once(once, [&] { open(); });
        if (!direct)
            return raw(off, n, dst) == n;

        const size_t a0 = off / AL * AL, a1 = (off + n + AL - 1) / AL * AL;
        if (a0 == off && a1 == off + n && (uintptr_t)dst % AL == 0)
            return raw(off, n, dst) >= n;

        thread_local Aligned b;
        for (size_t done = 0; done < n;) {
            const size_t pos = off + done, start = pos / AL * AL, skip = pos - start;
            const size_t take = std::min(n - done, IO_CH - skip), bytes = (skip + take + AL - 1) / AL * AL;
            uint8_t* p = b.get(bytes);
            if (raw(start, bytes, p) < skip + take)
                return false;

            memcpy((uint8_t*)dst + done, p + skip, take);
            done += take;
        }

        return true;
    }

    // the bytes read (direct: off, n and dst aligned; past EOF reads short)
    size_t raw(size_t off, size_t n, void* dst) const {
        size_t got = 0;
        while (got < n) {
            const size_t c = std::min<size_t>(n - got, (size_t)1 << 30);
#ifdef _WIN32
            thread_local Event ev;
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(off + got);
            ov.OffsetHigh = (DWORD)((off + got) >> 32);
            ov.hEvent = ev.h;
            DWORD r = 0;
            if (!ReadFile(h, (uint8_t*)dst + got, (DWORD)c, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING)
                break;

            if (!GetOverlappedResult(h, &ov, &r, TRUE) || !r)
                break;
#else
            const ssize_t r = pread(fd, (uint8_t*)dst + got, c, (off_t)(off + got));
            if (r <= 0)
                break;
#endif
            got += (size_t)r;
            if ((size_t)r < c)
                break;
        }

        return got;
    }
};

// several reads at once (rows of the n-gram table, an expert's three parts): Windows has them all in flight together
// (overlapped), elsewhere they run one after another. False if any comes back short.
struct Req {
    const File* f;
    size_t off, n;
    void* dst;
};

inline bool read_batch(Req* r, int k) {
    heap::Scope scope(heap::IO);
#ifdef _WIN32
    constexpr int batch = 64;
    if (k > batch) {
        bool ok = true;
        for (int i = 0; i < k; i += batch)
            ok &= read_batch(r + i, std::min(batch, k - i));
        return ok;
    }

    thread_local deque<Event> ev;
    thread_local deque<Aligned> buf;   // the direct reads' bounce buffers
    while ((int)ev.size() < k)
        ev.emplace_back();
    while ((int)buf.size() < k)
        buf.emplace_back();
    OVERLAPPED ov[batch]{};
    size_t a0[batch], len[batch];
    uint8_t* p[batch];
    bool issued[batch]{};
    bool ok = true;
    for (int i = 0; i < k; i++) {
        const File& f = *r[i].f;
        if (r[i].n > IO_CH - AL) {
            ok &= f.read(r[i].off, r[i].n, r[i].dst);
            continue;
        }

        std::call_once(f.once, [&] { f.open(); });
        a0[i] = f.direct ? r[i].off / AL * AL : r[i].off;
        len[i] = f.direct ? (r[i].off + r[i].n + AL - 1) / AL * AL - a0[i] : r[i].n;
        const bool bounce = f.direct && (a0[i] != r[i].off || len[i] != r[i].n || (uintptr_t)r[i].dst % AL);
        p[i] = bounce ? buf[i].get(len[i]) : (uint8_t*)r[i].dst;
        ov[i] = {};
        ov[i].Offset = (DWORD)a0[i];
        ov[i].OffsetHigh = (DWORD)(a0[i] >> 32);
        ov[i].hEvent = ev[i].h;
        issued[i] = ReadFile(f.h, p[i], (DWORD)len[i], nullptr, &ov[i]) || GetLastError() == ERROR_IO_PENDING;
        ok &= issued[i];
    }

    for (int i = 0; i < k; i++) {   // every issued read is waited for, so none lands in a buffer after its owner is gone
        if (!issued[i])
            continue;

        DWORD got = 0;
        if (!GetOverlappedResult(r[i].f->h, &ov[i], &got, TRUE) || got < r[i].off + r[i].n - a0[i]) {
            ok = false;
            continue;
        }

        if (p[i] != r[i].dst)
            memcpy(r[i].dst, p[i] + (r[i].off - a0[i]), r[i].n);
    }

    return ok;
#else
    bool ok = true;
    for (int i = 0; i < k; i++)
        ok &= r[i].f->read(r[i].off, r[i].n, r[i].dst);
    return ok;
#endif
}

// whole files (the KV snapshots): written to path.tmp, then renamed over path. Direct: the length is padded to 4 KiB
// (the reader knows the real length from its header)
inline bool write_file(const string& path, const uint8_t* src, size_t n, bool direct) {
    heap::Scope scope(heap::IO);
    const string tmp = path + ".tmp";
    size_t w = 0;
    thread_local Aligned b;
    const size_t m = direct ? (n + AL - 1) / AL * AL : n;
    auto chunk = [&](size_t bytes) -> const uint8_t* {
        if (!direct || ((uintptr_t)(src + w) % AL == 0 && w + bytes <= n))
            return src + w;

        uint8_t* p = b.get(bytes);
        const size_t take = std::min(bytes, n - w);
        memcpy(p, src + w, take);
        memset(p + take, 0, bytes - take);
        return p;
    };
#ifdef _WIN32
    HANDLE h = CreateFileA(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           direct ? FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH : FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return false;
    while (w < m) {
        DWORD c = 0;
        const size_t bytes = std::min(m - w, IO_CH);
        if (!WriteFile(h, chunk(bytes), (DWORD)bytes, &c, nullptr) || c != bytes)
            break;

        w += c;
    }

    CloseHandle(h);
    if (w < m || !MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(tmp.c_str());
        return false;
    }
#else
    int fd = direct ? ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644) : -1;
    if (fd < 0) {   // O_DIRECT refused: buffered
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        direct = false;
    }

    if (fd < 0)
        return false;

    const size_t mm = direct ? m : n;
    while (w < mm) {
        const size_t bytes = std::min(mm - w, IO_CH);
        const ssize_t r = ::write(fd, chunk(bytes), bytes);
        if (r != (ssize_t)bytes)
            break;

        w += bytes;
    }
    ::close(fd);
    if (w < mm || rename(tmp.c_str(), path.c_str())) {
        unlink(tmp.c_str());
        return false;
    }
#endif
    return true;
}

// Pinned slots for the expert caches' bundles, which the GPUs then read in place; the heap once all are in use
struct PinSlots {
    uint8_t* base = nullptr;
    size_t slot = 0, n = 0;   // slot bytes, slots
    mutex mu;
    vector<uint32_t> free;

    void init(uint8_t* p, size_t slot_bytes, size_t slots) {
        base = p;
        slot = slot_bytes;
        n = slots;
        for (size_t i = n; i-- > 0;)
            free.push_back((uint32_t)i);
    }

    bool has(const void* p) const { return p >= base && p < base + slot * n; }

    void* take(size_t bytes) {   // null: not a bundle, or none is free
        if (heap::current != heap::Experts || bytes > slot || bytes < slot / 4 * 3)
            return nullptr;
        lock_guard l(mu);
        if (free.empty())
            return nullptr;
        const size_t i = free.back();
        free.pop_back();
        return base + i * slot;
    }

    void give(void* p) {
        lock_guard l(mu);
        free.push_back((uint32_t)(((uint8_t*)p - base) / slot));
    }
};
inline PinSlots pins;

// 4 KiB-aligned, default-initialized allocator so direct_io reads land in a blob without a bounce copy or zero-fill
template <class T> struct PageAlloc {
    using value_type = T;
    using is_always_equal = std::true_type;
    template <class U> struct rebind {
        using other = PageAlloc<U>;
    };

    PageAlloc() = default;
    template <class U> PageAlloc(const PageAlloc<U>&) {}
    T* allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T))
            throw std::bad_array_new_length();
        void* p = pins.take(n * sizeof(T));
        return (T*)(p ? p : heap::allocate(n * sizeof(T), AL));
    }

    void deallocate(T* p, size_t) noexcept { pins.has(p) ? pins.give(p) : heap::release(p); }
    template <class U> void construct(U* p) noexcept { ::new ((void*)p) U; }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); }
    template <class U> bool operator==(const PageAlloc<U>&) const { return true; }
};

// LRU of byte blobs by key, at most cap bytes (0: none kept). get() loads a missing key once: concurrent getters of a
// key being loaded wait for that load, and a blob in use stays valid after its eviction (shared ownership). With a
// score, insertions that ask for it evict the lowest scored blobs instead of the least recent; with score_gate, every
// eviction picks the lowest scored blob and by_score insertions skip caching a blob scored no higher than the cache
// floor. With pool, up to that many freed blobs are kept for reuse via a shared-pointer deleter (fresh pages cost about
// as much as an NVMe read)
struct BlobLru {
    heap::Tag tag = heap::Experts;
    using Bytes = vector<uint8_t, PageAlloc<uint8_t>>;
    using Blob = shared_ptr<Bytes>;
    struct Spare {
        struct Entry {
            unique_ptr<Bytes> b;
            size_t sz;
            uint64_t t;
        };
        mutex mu;
        atomic<bool> enabled{ true };
        uint64_t tick = 0;
        vector<Entry> v;

        // oldest entry of the largest size bucket (excluding skip): { index, count }
        pair<size_t, size_t> victim(size_t skip) const {
            size_t bi = 0, bc = 0;
            for (size_t i = 0; i < v.size(); i++) {
                const size_t sz = v[i].sz;
                if (sz == skip)
                    continue;
                size_t c = 0;
                for (size_t j = i; j < v.size(); j++)
                    c += v[j].sz == sz;
                if (c > bc) {   // strict > keeps the oldest entry of each bucket and breaks ties by age
                    bc = c;
                    bi = i;
                }
            }
            return { bi, bc };
        }
    };
    mutex mu;
    list<pair<uint64_t, Blob>> lru;                                     // most recent first
    unordered_map<uint64_t, list<pair<uint64_t, Blob>>::iterator> at;   // key -> its place in lru
    unordered_map<uint64_t, std::shared_future<Blob>> busy;             // loads in flight
    size_t cap = 0, used = 0;                                           // bytes
    atomic<uint64_t> hits{ 0 }, misses{ 0 };
    function<double(uint64_t)> score;     // optional: a key's worth
    bool score_gate = false;              // with score: always evict by score, refresh stale low entries, and floor-gate by_score inserts
    vector<pair<double, uint64_t>> low;   // score: the last scan's lowest (score, key), lowest last
    size_t pool = 0;                      // evicted / uncached blobs kept for reuse at most
    shared_ptr<Spare> sp = make_shared<Spare>();

    ~BlobLru() {
        sp->enabled.store(false, std::memory_order_relaxed);
        lock_guard l(sp->mu);
        sp->v.clear();
    }

    // keep low.back() pointing to a live key (and, under score_gate, one whose score has not grown since the last scan)
    bool ensure_low() {
        while (!low.empty()) {
            const auto [sc, key] = low.back();
            // 25% hysteresis skips small drift while dropping entries promoted since the last scan
            if (!at.count(key) || (score_gate && score(key) > sc * 1.25)) {
                low.pop_back();
                continue;
            }
            return true;
        }
        if (lru.empty())
            return false;
        vector<pair<double, uint64_t>> v;
        v.reserve(lru.size());
        for (auto& e : lru)
            v.push_back({ score(e.first), e.first });
        const size_t m = std::min<size_t>(256, v.size());
        std::partial_sort(v.begin(), v.begin() + m, v.end());
        for (size_t i = m; i-- > 0;)
            low.push_back(v[i]);
        return !low.empty();
    }

    // evicts down to cap: the least recent blobs, or by_score (or always under score_gate) the lowest scored
    void trim(bool by_score = false) {
        while (used > cap && !lru.empty()) {
            if ((!score_gate && !by_score) || !score || !ensure_low()) {
                erase_locked(lru.back().first);
                continue;
            }
            const uint64_t k = low.back().second;
            low.pop_back();
            erase_locked(k);
        }
    }

    void set_cap(size_t c) {
        lock_guard l(mu);
        cap = c;
        sp->enabled.store(cap > 0, std::memory_order_relaxed);
        trim();
        if (!cap) {
            lock_guard sl(sp->mu);
            sp->v.clear();
        }
    }

    // an n-byte blob for a load: a spare one of that size, else a new one; returns to sp when its last holder drops it
    Blob blob(size_t n) {
        heap::Scope scope(tag);
        unique_ptr<Bytes> raw, drop;
        const size_t lim = pool;
        if (lim) {
            lock_guard l(sp->mu);
            const uint64_t now = ++sp->tick;
            for (size_t i = sp->v.size(); i-- > 0;)
                if (sp->v[i].sz == n) {
                    raw = std::move(sp->v[i].b);
                    sp->v.erase(sp->v.begin() + i);
                    break;
                }
            if (!raw && !sp->v.empty()) {
                // on a miss, free one mismatched spare when full or when the oldest entry has gone stale
                if (sp->v.size() >= lim) {
                    auto [bi, bc] = sp->victim(n);
                    if (bc) {
                        drop = std::move(sp->v[bi].b);
                        sp->v.erase(sp->v.begin() + bi);
                    }
                } else if (now - sp->v.front().t >= (uint64_t)lim * 16) {
                    drop = std::move(sp->v.front().b);
                    sp->v.erase(sp->v.begin());
                }
            }
        }
        drop.reset();
        if (!raw) {
            raw = make_unique<Bytes>(n);
            mem_local(raw->data(), n);   // on the node of this thread (first-touch on the load/copy that follows)
        }
        if (!lim)
            return Blob(raw.release());
        auto s = sp;
        return Blob(raw.release(), [s, lim](Bytes* p) {
            unique_ptr<Bytes> own(p);
            if (s->enabled.load(std::memory_order_relaxed)) {
                lock_guard l(s->mu);
                if (s->enabled.load(std::memory_order_relaxed)) {
                    const size_t sz = own->size();
                    const uint64_t now = ++s->tick;
                    if (s->v.size() < lim) {
                        s->v.push_back({ std::move(own), sz, now });
                    } else {
                        size_t mine = 0;
                        for (const auto& e : s->v)
                            mine += e.sz == sz;
                        auto [bi, bc] = s->victim(sz);
                        if (bc > mine + 1) {
                            unique_ptr<Bytes> old = std::move(s->v[bi].b);
                            s->v.erase(s->v.begin() + bi);
                            s->v.push_back({ std::move(own), sz, now });
                            own = std::move(old);
                        }
                    }
                }
            }
        });
    }

    void put_locked(uint64_t k, const Blob& b, bool by_score = false) {
        if (at.count(k) || b->size() > cap)
            return;
        if (score_gate && by_score && score && used + b->size() > cap && ensure_low() && score(k) <= score(low.back().second))
            return;

        lru.emplace_front(k, b);
        at[k] = lru.begin();
        used += b->size();
        trim(by_score);
    }

    void put(uint64_t k, const Blob& b) {
        heap::Scope scope(tag);
        lock_guard l(mu);
        put_locked(k, b);
    }

    Blob find(uint64_t k) {
        lock_guard l(mu);
        auto it = at.find(k);
        if (it == at.end())
            return nullptr;

        lru.splice(lru.begin(), lru, it->second);
        return it->second->second;
    }

    void erase(uint64_t k) {
        lock_guard l(mu);
        erase_locked(k);
    }

    void erase_locked(uint64_t k) {
        auto it = at.find(k);
        if (it == at.end())
            return;

        used -= it->second->second->size();
        lru.erase(it->second);
        at.erase(it);
    }

    // the blob of key k, loaded on a miss: load(uint8_t* dst) fills n bytes; count: in hits / misses; by_score: its
    // insertion evicts by score (and gates admission on the cache floor under score_gate)
    template <class L> Blob get(uint64_t k, size_t n, L&& load, bool count = true, bool by_score = false) {
        heap::Scope scope(tag);
        unique_lock l(mu);
        if (auto it = at.find(k); it != at.end()) {
            lru.splice(lru.begin(), lru, it->second);
            hits += count;
            return it->second->second;
        }

        if (auto it = busy.find(k); it != busy.end()) {   // shares a read in flight
            auto f = it->second;
            l.unlock();
            return f.get();
        }

        std::promise<Blob> pr;
        busy[k] = pr.get_future().share();
        misses += count;
        l.unlock();
        auto b = blob(n);
        load(b->data());
        l.lock();
        busy.erase(k);
        put_locked(k, b, by_score);
        l.unlock();
        pr.set_value(b);
        return b;
    }
};

// LRU of fixed-size rows in one arena; its budget allows for the index, links and allocation headers. Or the
// whole table (init_flat, when the cache can hold it): one array filled in FC chunks by load_flat, no index, no eviction;
// a row of a chunk not loaded yet is a miss
struct RowLru {
    // the whole table
    static constexpr size_t FC = 64u << 20;   // load chunk bytes
    Aligned flat;
    size_t flat_n = 0;                  // its bytes (0: an LRU)
    unique_ptr<atomic<bool>[]> ready;   // per chunk: loaded

    // the LRU: rows in slots of data, a doubly linked list of slots, most recent first
    static constexpr uint32_t NIL = 0xffffffffu;
    mutex mu;
    size_t rb = 0;     // row bytes
    size_t nmax = 0;   // slots
    vector<uint8_t, heap::Allocator<uint8_t, heap::Ngram>> data;
    vector<uint64_t, heap::Allocator<uint64_t, heap::Ngram>> key;          // per slot: its row's key
    vector<uint32_t, heap::Allocator<uint32_t, heap::Ngram>> prev, next;   // per slot: its neighbours in the list
    uint32_t head = NIL, tail = NIL;
    uint32_t used = 0;                      // slots in use
    unordered_map<uint64_t, uint32_t> at;   // key -> slot
    atomic<uint64_t> hits{ 0 }, misses{ 0 };

    void init_flat(size_t row_bytes, size_t table) {
        heap::Scope scope(heap::Ngram);
        init(row_bytes, 0);
        mem_local(flat.get(table), table);   // chunks on their loaders' nodes (spread over the workers' CPUs)
        ready.reset(new atomic<bool>[(table + FC - 1) / FC]());
        flat_n = table;
    }

    // chunk c of the table, by read(table offset, bytes, dst) (the threads loading a table take chunks in turn); false
    // when there are no more
    bool load_flat(size_t c, const function<bool(size_t, size_t, void*)>& read) {
        if (c * FC >= flat_n)
            return false;

        const size_t n = std::min(FC, flat_n - c * FC);
        if (!read(c * FC, n, flat.p + c * FC)) {
            fprintf(stderr, "cannot read chunk %zu of a table\n", c);
            exit(1);
        }

        ready[c] = true;
        return true;
    }

    // an LRU of rows of row_bytes in about cap bytes
    void init(size_t row_bytes, size_t cap) {
        heap::Scope scope(heap::Ngram);
        lock_guard l(mu);
        flat.release();
        flat_n = 0;
        ready.reset();
        rb = row_bytes;
        nmax = rb ? std::min<size_t>(cap / (rb + 96 + heap::overhead), NIL - 1) : 0;
        data.clear();
        data.shrink_to_fit();
        key.clear();
        key.shrink_to_fit();
        prev.clear();
        prev.shrink_to_fit();
        next.clear();
        next.shrink_to_fit();
        decltype(at){}.swap(at);
        head = tail = NIL;
        used = 0;

        // no copies while growing: pages are touched as rows arrive
        data.reserve(nmax * rb);
        key.reserve(nmax);
        prev.reserve(nmax);
        next.reserve(nmax);
        mem_local(data.data(), nmax * rb);
        at.reserve(nmax);
    }

    void unlink(uint32_t s) {
        (prev[s] == NIL ? head : next[prev[s]]) = next[s];
        (next[s] == NIL ? tail : prev[next[s]]) = prev[s];
    }

    void front(uint32_t s) {
        prev[s] = NIL;
        next[s] = head;
        (head == NIL ? tail : prev[head]) = s;
        head = s;
    }

    // row k into out; false on a miss
    bool get(uint64_t k, uint8_t* out) {
        if (flat_n) {
            const size_t o = k * rb;
            if (!ready[o / FC] || !ready[(o + rb - 1) / FC]) {
                misses++;
                return false;
            }

            memcpy(out, flat.p + o, rb);
            hits++;
            return true;
        }

        lock_guard l(mu);
        auto it = at.find(k);
        if (it == at.end()) {
            misses++;
            return false;
        }

        const uint32_t s = it->second;
        if (head != s) {
            unlink(s);
            front(s);
        }

        memcpy(out, &data[(size_t)s * rb], rb);
        hits++;
        return true;
    }

    // row k from row, in the least recent row's slot when the cache is full
    void put(uint64_t k, const uint8_t* row) {
        heap::Scope scope(heap::Ngram);
        if (flat_n)
            return;

        lock_guard l(mu);
        if (!nmax || at.count(k))
            return;

        uint32_t s;
        if (used < nmax) {
            s = used++;
            if (data.size() < (size_t)used * rb) {   // grows in steps as rows arrive, within the reserve
                const size_t n = std::min<size_t>(nmax, std::max<size_t>(used * 2, 4096));
                data.resize(n * rb);
                key.resize(n);
                prev.resize(n);
                next.resize(n);
            }
        } else {   // the least recent row goes
            s = tail;
            unlink(s);
            at.erase(key[s]);
        }

        key[s] = k;
        memcpy(&data[(size_t)s * rb], row, rb);
        front(s);
        at[k] = s;
    }
};
}   // namespace fio
