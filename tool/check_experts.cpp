#include "../rt/experts.h"
#include <cassert>

int main() {
    ExpertCache cache;
    cache.domains({ nullptr }, 16u << 20);
    auto& layer = cache.L[0];
    layer.ldg = layer.ldd = 1;
    const size_t bytes = 2 * ExpertCache::FF + ExpertCache::D;
    layer.bytes = 4096;
    auto payload = [&](int e) {
        auto b = make_shared<fio::BlobLru::Bytes>(bytes);
        assert((uintptr_t)b->data() % fio::AL == 0);
        for (size_t i = 0; i < bytes; i++)
            (*b)[i] = (uint8_t)((e * 17 + i * 13) % 251);
        return b;
    };

    vector<fio::BlobLru::Blob> gpu;
    for (int e = 0; e < ExpertCache::NE; e++) {
        if (e < 4) {
            layer.slot[e] = e;
            layer.ex.push_back(e);
            gpu.push_back(payload(e));
        } else
            cache.dram[0]->put(e, payload(e));
    }

    uint32_t rng = 1;
    for (int round = 0; round < 400; round++) {
        cache.keep_host = round >= 200;
        vector<int> miss;
        while (miss.size() < 4) {
            rng = rng * 1664525 + 1013904223;
            const int e = (rng >> 16) % ExpertCache::NE;
            if (layer.slot[e] < 0 && std::find(miss.begin(), miss.end(), e) == miss.end())
                miss.push_back(e);
        }

        ExpertCache::Swaps swaps;
        int map[ExpertCache::NE], full[ExpertCache::NE];
        cache.choose(0, miss, 0, 4, swaps, map, full);
        vector<fio::BlobLru::Blob> victims;
        for (const auto& swap : swaps) {
            assert(swap.keep == (!cache.keep_host || !cache.dram[0]->find(swap.cold)));
            assert(map[swap.hot] == swap.slot && full[swap.cold] == -1);
            victims.push_back(gpu[swap.slot]);
            auto b = make_shared<fio::BlobLru::Bytes>(bytes);
            cache.fetch(0, swap, b->data());
            assert(*b == *payload(swap.hot));
            gpu[swap.slot] = b;
        }

        for (size_t i = 0; i < swaps.size(); i++)
            cache.retain(0, swaps[i], victims[i]->data());
        assert(cache.duplicate_bytes() == (cache.keep_host ? 4 * bytes : 0));
        assert(cache.dram_bytes() == (ExpertCache::NE - (cache.keep_host ? 0 : 4)) * bytes);
        for (int slot = 0; slot < 4; slot++) {
            const int e = layer.ex[slot];
            assert(layer.slot[e] == slot && *gpu[slot] == *payload(e));
        }
    }

    cache.set_dram(3 * bytes);
    assert(cache.dram_bytes() == 3 * bytes);
    cache.set_dram(0);
    ExpertCache::Swaps discarded;
    int map[ExpertCache::NE], full[ExpertCache::NE], cold = 0;
    while (layer.slot[cold] >= 0)
        cold++;
    cache.choose(0, { cold }, 0, 1, discarded, map, full);
    assert(!discarded[0].keep && cache.dram_bytes() == 0);

    Step step;
    vector<Job*> jobs;
    for (int i = 0; i < 64; i++)
        jobs.push_back(add_job(&step, &cache.gate[0], K_ROUTE, 0));
    step.left = 64;
    vector<thread> producers;
    for (int t = 0; t < 8; t++)
        producers.emplace_back([&, t] {
            for (int i = t; i < 64; i += 8)
                cache.gate[0].push(jobs[i]);
        });
    for (auto& t : producers)
        t.join();
    assert(step.left == 63);
    for (int i = 0; i < 64; i++)
        cache.gate[0].unlock();
    assert(step.left == 0 && !cache.gate[0].held && cache.gate[0].pending.empty());
    vector<uint8_t> all(ExpertCache::NE * layer.bytes);
    for (int e = 0; e < ExpertCache::NE; e++)
        memcpy(all.data() + e * layer.bytes, payload(e)->data(), bytes);
    cache.full = true;
    cache.full_bytes = all.size();
    cache.host_layer[0] = all.data();
    cache.set_dram(16u << 20);
    assert(cache.dram[0]->cap == 0 && cache.dram_bytes() == all.size());
    cold = 0;
    while (layer.slot[cold] >= 0)
        cold++;
    ExpertCache::Swaps preloaded;
    cache.choose(0, { cold }, 0, 1, preloaded, map, full);
    assert(!preloaded[0].keep);
    fio::BlobLru::Bytes got(bytes);
    cache.fetch(0, preloaded[0], got.data());
    assert(got == *payload(cold) && cache.full_hits == 1 && cache.dram[0]->at.empty());
    assert(cache.duplicate_bytes() == 4 * layer.bytes);

    // max_spares (expert_spares) controls spare slots reserved per layer by fill()
    for (int sp : { 0, 2, 8 }) {
        ExpertCache c2;
        for (int i = 0; i < ExpertCache::NL * ExpertCache::NE; i++)
            c2.cnt[i] = 0;
        c2.seed();
        c2.L[0].bytes = 4096;
        c2.L[1].bytes = 4096;
        c2.max_spares = sp;
        c2.fill(vector<int>(ExpertCache::NL, 0), { (size_t)20 * 4096 }, true);
        assert((int)c2.L[0].spares.size() == sp && (int)c2.L[1].spares.size() == sp);
        assert(c2.resident() == 20 - 2 * sp);
        assert(c2.bytes_on(0) == (size_t)20 * 4096);
    }

    // recent() default (layer_balanced=false) matches uncapped decay, while layer_balanced=true keeps both dram_score
    // and long-step score totals at S0 without inflating single-token decode steps past unit weight w[l]
    {
        vector<int> ids;
        ids.reserve(8000 * 10);
        for (int t = 0; t < 8000; t++)
            for (int k = 0; k < 10; k++)
                ids.push_back((t * 7 + k * 31) % ExpertCache::NE);

        ExpertCache c3_off;
        c3_off.domains({ nullptr }, 16u << 20);
        assert(!c3_off.layer_balanced && c3_off.dram[0]->pool == 32 && !c3_off.dram[0]->score_gate);
        for (int l = 0; l < 2; l++)
            for (int e = 0; e < ExpertCache::NE; e++)
                c3_off.cnt[l * ExpertCache::NE + e] = 100 + (e == 0 ? 5000 : (e % 17) * 20);
        c3_off.seed();
        c3_off.recent(0, ids.data(), (int)ids.size(), 8000);
        assert(fabs(c3_off.w[0] - exp2((1 + 8000 / 32.0) / ExpertCache::HALF)) < 1e-9);
        double off0 = 0, off1 = 0;
        for (int e = 0; e < ExpertCache::NE; e++) {
            off0 += c3_off.dram_score(0, e);
            off1 += c3_off.dram_score(1, e);
        }
        assert(off0 < off1 * 0.05);

        ExpertCache c3_on;
        c3_on.layer_balanced = true;
        c3_on.domains({ nullptr }, 16u << 20);
        assert(c3_on.dram[0]->pool == 48 && c3_on.dram[0]->score_gate);
        for (int l = 0; l < 2; l++)
            for (int e = 0; e < ExpertCache::NE; e++)
                c3_on.cnt[l * ExpertCache::NE + e] = 100 + (e == 0 ? 5000 : (e % 17) * 20);
        c3_on.seed();
        for (int step = 0; step < 4; step++)
            c3_on.recent(0, ids.data(), (int)ids.size(), 8000);
        double sum0 = 0, sum1 = 0, rsum0 = 0;
        for (int e = 0; e < ExpertCache::NE; e++) {
            sum0 += c3_on.dram_score(0, e);
            sum1 += c3_on.dram_score(1, e);
            rsum0 += c3_on.score(0, e);
        }
        assert(fabs(sum0 - ExpertCache::S0) < 1e-6 && fabs(sum1 - ExpertCache::S0) < 1e-6);
        assert(fabs(rsum0 - ExpertCache::S0) < 1e-6);
        assert(c3_on.score(0, 0) > 2.0);

        // T=1 decode: dscale > w[l], so rscale is capped at w[l] (unit weight, no variance inflation) while drec stays S0
        const double before = c3_on.score(0, 1);
        const int dec_ids[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        c3_on.recent(0, dec_ids, 10, 1);
        const double dec1 = exp2((1 + 1 / 32.0) / ExpertCache::HALF);
        assert(fabs(c3_on.score(0, 1) - (before + 1 + ExpertCache::B) / dec1) < 1e-9);
        double dsum_dec = 0;
        for (int e = 0; e < ExpertCache::NE; e++)
            dsum_dec += c3_on.dram_score(0, e);
        assert(fabs(dsum_dec - ExpertCache::S0) < 1e-6);
    }

    // BlobLru: default (score_gate=false) preserves legacy eviction (by_score evicts without floor gating; !by_score
    // evicts lru.back()); score_gate=true rejects cold prompt misses (recycling the spare pool) and evicts decode misses
    // by score
    {
        unordered_map<uint64_t, double> sc = { { 1, 13.0 }, { 2, 12.0 }, { 3, 11.0 }, { 4, 10.0 },
                                               { 5, 1.0 },  { 6, 20.0 }, { 7, 0.5 } };
        auto fill_k = [&](uint64_t k) {
            return [k, bytes](uint8_t* p) { memset(p, (int)k, bytes); };
        };

        fio::BlobLru lru_off;
        lru_off.score = [&](uint64_t k) { return sc[k]; };
        lru_off.pool = 4;
        lru_off.set_cap(4 * bytes);
        for (uint64_t k : { 1ull, 2ull, 3ull, 4ull })
            lru_off.get(k, bytes, fill_k(k), true, false);
        auto a6 = lru_off.get(6, bytes, fill_k(6), true, true);   // populates low and evicts k=4 (10.0)
        assert(lru_off.at.count(6) && !lru_off.at.count(4) && lru_off.at.count(1));
        auto a5 = lru_off.get(5, bytes, fill_k(5), true, true);   // no floor gate: enters and evicts k=3 (11.0)
        assert(lru_off.at.count(5) && !lru_off.at.count(3));
        auto a7 = lru_off.get(7, bytes, fill_k(7), true, false);  // !by_score: evicts lru.back() = k=1 (13.0)
        assert(lru_off.at.count(7) && !lru_off.at.count(1) && lru_off.at.count(2));

        fio::BlobLru lru_on;
        lru_on.score = [&](uint64_t k) { return sc[k]; };
        lru_on.score_gate = true;
        lru_on.pool = 4;
        lru_on.set_cap(4 * bytes);
        for (uint64_t k : { 1ull, 2ull, 3ull, 4ull })
            lru_on.get(k, bytes, fill_k(k), true, false);
        // k=1 is oldest in lru (lru.back()), k=4 has lowest score (10.0)
        {
            auto b5 = lru_on.get(5, bytes, fill_k(5), true, true);   // gated cold prompt miss: rejected
            assert((*b5)[0] == 5 && !lru_on.at.count(5) && lru_on.at.count(4));
        }
        assert(lru_on.sp->v.size() == 1);   // rejected blob returned to spare pool on drop
        auto b6 = lru_on.get(6, bytes, fill_k(6), true, true);       // gated hot prompt miss: admitted, evicts k=4 (10.0)
        assert(lru_on.at.count(6) && !lru_on.at.count(4) && lru_on.at.count(1));
        auto b7 = lru_on.get(7, bytes, fill_k(7), true, false);      // ungated decode miss: admitted, evicts k=3 (11.0), not k=1 (13.0)
        assert(lru_on.at.count(7) && !lru_on.at.count(3) && lru_on.at.count(1));
    }

    // BlobLru::Spare with mixed blob sizes: reuses exact-size buffers LIFO, evicts oldest of largest mismatched bucket
    // on a full miss, balances buckets in the deleter without thrashing, and drops stale entries below pool cap
    {
        fio::BlobLru mix;
        mix.pool = 4;
        mix.set_cap(4096);
        const size_t sA = 1024, sB = 2048;
        auto count_sz = [&](size_t sz) {
            size_t c = 0;
            for (const auto& e : mix.sp->v)
                c += e.sz == sz;
            return c;
        };
        auto check_ordered = [&] {
            for (size_t i = 1; i < mix.sp->v.size(); i++)
                assert(mix.sp->v[i - 1].t < mix.sp->v[i].t);
        };

        // 1. Fill pool with sA
        {
            vector<fio::BlobLru::Blob> hold;
            for (int i = 0; i < 4; i++)
                hold.push_back(mix.blob(sA));
        }
        assert(mix.sp->v.size() == 4 && count_sz(sA) == 4 && count_sz(sB) == 0);
        check_ordered();

        // 2. Full-pool miss on sB drops one oldest sA, returns sB on drop, and reuses the same sB buffer LIFO
        const uint8_t* ptr_b = nullptr;
        {
            auto b = mix.blob(sB);
            assert(b->size() == sB && mix.sp->v.size() == 3 && count_sz(sA) == 3);
            ptr_b = b->data();
        }
        assert(mix.sp->v.size() == 4 && count_sz(sA) == 3 && count_sz(sB) == 1);
        check_ordered();
        {
            auto b2 = mix.blob(sB);
            assert(b2->data() == ptr_b && mix.sp->v.size() == 3);
        }
        assert(mix.sp->v.size() == 4 && count_sz(sA) == 3 && count_sz(sB) == 1);

        // 3. Deleter rebalances from 3/1 to 2/2 when pool is full, then stops (no thrash on 3rd sB return)
        {
            auto b0 = mix.blob(sB);   // hits pooled sB -> v has 3 sA
            auto b1 = mix.blob(sB);   // miss -> fresh sB
            auto b2 = mix.blob(sB);   // miss -> fresh sB
            b0.reset();               // fills pool back to 4 (3 sA, 1 sB)
            assert(mix.sp->v.size() == 4 && count_sz(sA) == 3 && count_sz(sB) == 1);
            b1.reset();               // full pool, bc(3) > mine(1) + 1 -> evicts oldest sA -> 2 sA, 2 sB
            assert(mix.sp->v.size() == 4 && count_sz(sA) == 2 && count_sz(sB) == 2);
            b2.reset();               // full pool, bc(2) <= mine(2) + 1 -> freed, stays 2 sA, 2 sB
            assert(mix.sp->v.size() == 4 && count_sz(sA) == 2 && count_sz(sB) == 2);
            check_ordered();
        }

        // 4. Alternating bursts of 2 sA + 2 sB reuse the same buffers with zero fresh allocations
        {
            auto a0 = mix.blob(sA), a1 = mix.blob(sA), b0 = mix.blob(sB), b1 = mix.blob(sB);
            const uint8_t *pa0 = a0->data(), *pa1 = a1->data(), *pb0 = b0->data(), *pb1 = b1->data();
            a0.reset();
            a1.reset();
            b0.reset();
            b1.reset();
            auto a2 = mix.blob(sA), a3 = mix.blob(sA), b2 = mix.blob(sB), b3 = mix.blob(sB);
            assert((a2->data() == pa0 && a3->data() == pa1) || (a2->data() == pa1 && a3->data() == pa0));
            assert((b2->data() == pb0 && b3->data() == pb1) || (b2->data() == pb1 && b3->data() == pb0));
        }

        // 5. Below pool cap, a stale mismatched front entry (>= 16 * lim ticks old) is dropped on a miss
        mix.set_cap(0);
        mix.set_cap(4096);
        {
            auto b = mix.blob(sB);
        }
        assert(mix.sp->v.size() == 1 && count_sz(sB) == 1);
        for (int i = 0; i < 40; i++) {
            auto a = mix.blob(sA);
        }
        assert(mix.sp->v.size() == 2 && count_sz(sB) == 1 && count_sz(sA) == 1);
        {
            auto a1 = mix.blob(sA);   // takes pooled sA -> only stale sB remains at front
            auto a2 = mix.blob(sA);   // miss with v.size() < lim and age >= 16 * 4 -> drops stale sB
            assert(mix.sp->v.empty());
        }
        assert(mix.sp->v.size() == 2 && count_sz(sA) == 2 && count_sz(sB) == 0);
    }

    // PreStage: disabled when layer_balanced=false; when layer_balanced=true, carves <= 1/8 of expert_dram_mib (at most
    // PRE_CAP slots, 0 extra RAM, 0 writes to BlobLru), recycles slots on take/drop/purge, and stays idempotent on live
    // set_dram() calls with unchanged budget
    {
        const size_t total = 256 * bytes;

        ExpertCache c4_off;
        c4_off.L[0].ldg = c4_off.L[0].ldd = 1;
        c4_off.L[0].bytes = 4096;
        c4_off.domains({ nullptr }, total);
        assert(c4_off.pre.cap.load() == 0 && c4_off.dram[0]->cap == total && !c4_off.pre.acquire(bytes));

        ExpertCache c4_on;
        c4_on.layer_balanced = true;
        c4_on.L[0].ldg = c4_on.L[0].ldd = 1;
        c4_on.L[0].bytes = 4096;
        c4_on.domains({ nullptr }, total);
        assert(c4_on.pre.cap.load() == 32 && c4_on.pre.free_count() == 32);
        assert(c4_on.dram[0]->cap == total - 32 * bytes);

        vector<fio::BlobLru::Blob> held;
        uint64_t g0 = 0;
        for (int i = 0; i < 32; i++) {
            uint64_t gi = 0;
            auto b = c4_on.pre.acquire(bytes, &gi);
            assert(b && b->size() == bytes);
            if (i == 0)
                g0 = gi;
            else
                assert(gi == g0);
            held.push_back(std::move(b));
        }
        assert(c4_on.pre.free_count() == 0 && !c4_on.pre.acquire(bytes));

        const uint64_t k0 = 0ull * ExpertCache::NE + 5;
        const uint64_t k1 = 1ull * ExpertCache::NE + 7;
        const uint64_t k2 = 2ull * ExpertCache::NE + 9;
        memset(held[0]->data(), 0x11, bytes);
        memset(held[1]->data(), 0x22, bytes);
        memset(held[2]->data(), 0x33, bytes);
        c4_on.pre.put(k0, std::move(held[0]), g0);
        c4_on.pre.put(k1, std::move(held[1]), g0);
        c4_on.pre.put(k2, std::move(held[2]), g0);
        c4_on.pre.put(k1, std::move(held[3]), g0);   // duplicate drops and immediately recycles 1 slot
        assert(c4_on.pre.free_count() == 1);
        held.clear();
        assert(c4_on.pre.free_count() == 29);

        c4_on.set_dram(total);   // unchanged budget must not bump gen or wipe active PreStage entries
        {
            auto b1 = c4_on.pre.take(k1);
            assert(b1 && (*b1)[0] == 0x22 && !c4_on.pre.take(k1));
        }
        assert(c4_on.pre.free_count() == 30);

        c4_on.pre.purge_upto(1, ExpertCache::NE);   // drops layer 0, keeps layer 2
        assert(c4_on.pre.free_count() == 31 && !c4_on.pre.take(k0));
        {
            auto b2 = c4_on.pre.take(k2);
            assert(b2 && (*b2)[0] == 0x33);
        }
        assert(c4_on.pre.free_count() == 32);

        // Live reconfiguration during an in-flight read: stale-generation put must be rejected without touching the new
        // pool's map or free_slots
        {
            uint64_t g_old = 0, g_new = 0;
            auto b_old = c4_on.pre.acquire(bytes, &g_old);
            assert(b_old && g_old == g0 && c4_on.pre.free_count() == 31);
            memset(b_old->data(), 0x44, bytes);

            c4_on.set_dram(128 * bytes);   // resizes PreStage 32 -> 16 slots and advances gen
            assert(c4_on.pre.cap.load() == 16 && c4_on.pre.free_count() == 16);
            assert(c4_on.dram[0]->cap == 128 * bytes - 16 * bytes);
            assert(!c4_on.pre.acquire(bytes + 64));   // mismatched payload rejected

            c4_on.pre.put(k0, std::move(b_old), g_old);   // stale generation rejected and freed via old deleter
            assert(!c4_on.pre.take(k0) && c4_on.pre.free_count() == 16);

            auto b_new = c4_on.pre.acquire(bytes, &g_new);
            assert(b_new && g_new != g_old && c4_on.pre.free_count() == 15);
            memset(b_new->data(), 0x55, bytes);
            c4_on.set_dram(128 * bytes);   // idempotent live reload preserves g_new
            c4_on.pre.put(k0, std::move(b_new), g_new);
            {
                auto got = c4_on.pre.take(k0);
                assert(got && (*got)[0] == 0x55);
            }
            assert(c4_on.pre.free_count() == 16);
        }
        assert(c4_on.dram[0]->at.empty() && c4_on.dram[0]->used == 0);   // 0 writes to BlobLru

        c4_on.set_dram(40 * bytes);   // (40 / 8) = 5 < 8 -> disabled, full budget to BlobLru
        assert(c4_on.pre.cap.load() == 0 && c4_on.dram[0]->cap == 40 * bytes && !c4_on.pre.acquire(bytes));
        c4_on.set_dram(ExpertCache::NE * bytes);   // room for every non-resident bundle: nothing to read ahead
        assert(c4_on.pre.cap.load() == 0 && c4_on.dram[0]->cap == ExpertCache::NE * bytes);
        c4_on.set_dram(0);
        assert(c4_on.pre.cap.load() == 0 && c4_on.dram[0]->cap == 0);
    }

    puts("expert exchanges, full preload, recent() EMA, score-gated BlobLru and PreStage: OK");
}
