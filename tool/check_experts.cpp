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

    // recent() default (layer_balanced=false) matches uncapped decay, while layer_balanced=true preserves per-layer
    // dram_score total S0 and keeps score above the promotion floor on long steps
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
        double sum0 = 0, sum1 = 0;
        for (int e = 0; e < ExpertCache::NE; e++) {
            sum0 += c3_on.dram_score(0, e);
            sum1 += c3_on.dram_score(1, e);
        }
        assert(fabs(sum0 - ExpertCache::S0) < 1e-6 && fabs(sum1 - ExpertCache::S0) < 1e-6);
        assert(c3_on.score(0, 0) > 2.0);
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

    puts("expert exchanges, full preload, recent() EMA and score-gated BlobLru: OK");
}
