#pragma once
// Stored ZIP/ZIP64 entries are byte ranges in one positional-I/O file. No extraction or decompression.
#include "../src/std.h"
#include "fileio.h"

namespace fbr {

struct Zip {
    struct Entry {
        size_t off, size;
    };

    shared_ptr<fio::File> file = make_shared<fio::File>();
    shared_ptr<const uint8_t> data;
    unordered_map<string, Entry> entries;

    static uint16_t u16(const uint8_t* p) { return p[0] | uint16_t(p[1]) << 8; }
    static uint32_t u32(const uint8_t* p) { return u16(p) | uint32_t(u16(p + 2)) << 16; }
    static uint64_t u64(const uint8_t* p) { return u32(p) | uint64_t(u32(p + 4)) << 32; }
    bool range(size_t off, size_t n) const { return off <= file->size && n <= file->size - off; }

    bool load(const string& path, bool direct) {
        if (!file->init(path, direct) || file->size < 22)
            return false;

        const size_t n = std::min<size_t>(file->size, 65535 + 22);
        vector<uint8_t> tail(n);
        if (!file->read(file->size - n, n, tail.data()))
            return false;

        size_t e = n - 22;
        for (;;) {
            if (u32(&tail[e]) == 0x06054b50 && e + 22 + u16(&tail[e + 20]) == n)
                break;

            if (!e--)
                return false;
        }

        const auto* p = &tail[e];
        if (u16(p + 4) || u16(p + 6) || u16(p + 8) != u16(p + 10))
            return false;

        uint64_t count = u16(p + 10), bytes = u32(p + 12), off = u32(p + 16);
        const size_t end = file->size - n + e;
        if (count == 65535 || bytes == UINT32_MAX || off == UINT32_MAX) {
            uint8_t loc[20], z[56];
            if (end < 20 || !file->read(end - 20, 20, loc) || u32(loc) != 0x07064b50 || u32(loc + 4) || u32(loc + 16) != 1)
                return false;

            const uint64_t zo = u64(loc + 8);
            if (!range(zo, sizeof z) || !file->read(zo, sizeof z, z) || u32(z) != 0x06064b50 || u64(z + 4) < 44 || u32(z + 16) ||
                u32(z + 20) || u64(z + 24) != u64(z + 32))
                return false;
            count = u64(z + 32);
            bytes = u64(z + 40);
            off = u64(z + 48);
        }

        if (!range(off, bytes) || off > end || bytes > end - off || bytes > (64u << 20) || count > bytes / 46)
            return false;

        vector<uint8_t> cd(bytes);
        if (!file->read(off, bytes, cd.data()))
            return false;

        size_t at = 0;
        for (uint64_t i = 0; i < count; i++) {
            if (at > cd.size() || cd.size() - at < 46)
                return false;

            p = &cd[at];
            const size_t nl = u16(p + 28), xl = u16(p + 30), cl = u16(p + 32);
            if (u32(p) != 0x02014b50 || u16(p + 10) || (u16(p + 8) & ~uint16_t(0x808)) || u16(p + 34) || 46 + nl + xl + cl > cd.size() - at)
                return false;

            uint64_t size = u32(p + 24), packed = u32(p + 20), local = u32(p + 42);
            bool extended = false;
            for (size_t x = 46 + nl; x < 46 + nl + xl;) {
                if (46 + nl + xl - x < 4)
                    return false;

                const size_t len = u16(p + x + 2), stop = x + 4 + len;
                if (stop > 46 + nl + xl)
                    return false;

                if (u16(p + x) == 1) {
                    size_t q = x + 4;
                    for (auto* v : { &size, &packed, &local })
                        if (*v == UINT32_MAX) {
                            if (stop - q < 8)
                                return false;

                            *v = u64(p + q);
                            q += 8;
                        }
                    extended = true;
                }

                x = stop;
            }

            if ((!extended && (size == UINT32_MAX || packed == UINT32_MAX || local == UINT32_MAX)) || size != packed)
                return false;

            uint8_t h[30];
            if (!range(local, sizeof h) || !file->read(local, sizeof h, h) || u32(h) != 0x04034b50 || u16(h + 8) ||
                u16(h + 6) != u16(p + 8) || u16(h + 26) != nl)
                return false;
            const size_t data = local + 30 + nl + u16(h + 28);
            if (!range(data, size) || data > off || size > off - data)
                return false;

            string name((const char*)p + 46, nl), actual(nl, '\0');
            if (!file->read(local + 30, nl, actual.data()) || actual != name || !entries.emplace(name, Entry{ data, size }).second)
                return false;

            at += 46 + nl + xl + cl;
        }

        return at == cd.size();
    }

    bool read(const string& name, vector<uint8_t>& out) const {
        auto it = entries.find(name);
        if (it == entries.end())
            return false;

        out.resize(it->second.size);
        return out.empty() || file->read(it->second.off, out.size(), out.data());
    }
};

inline bool zipped(const string& path) {
    return path.size() >= 4 && path.compare(path.size() - 4, 4, ".zip") == 0;
}

inline string model_part(const string& path, const string& part) {
    if (zipped(path))
        return path + "#" + part + ".manifest.txt";
    if (path.ends_with(".gguf"))   // <name>-<part>.gguf beside <name>-00001-of-0000N.gguf
        return path.substr(0, path.rfind("-00001-of-")) + "-" + part + ".gguf";

    const size_t q = path.rfind(".manifest.txt");
    return q == string::npos ? path + "-" + part : path.substr(0, q) + "-" + part + ".manifest.txt";
}

}
