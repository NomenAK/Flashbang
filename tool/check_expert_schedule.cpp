#include "../rt/qfn.h"
#include <cassert>
#include <cstdlib>

Glue g_glue;

// two experts of one row: both in `chunks` chunks, or (mixed) the second whole
void check(int chunks, bool mixed = false) {
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    CpuLane cpu(0, "CPU", &pool, 0, 32), io(1, "IO", &pool, 0, 1);
    TensorCache tc;
    ExpertCache cache;
    cache.domains({ &cpu }, 0);
    cache.io = &io;
    cache.full = true;
    qfn::Model model(tc, nullptr, &cpu, &cache, 0, 1, 1);
    qfn::Pipe pipe;
    auto mo = make_shared<qfn::Model::Moe>();
    mo->C = mo->Cd = { chunks, mixed ? 1 : chunks };   // as many down chunks as gate / up ones
    mo->split = chunks > 1 && !mixed;
    mo->used = { 0, 1 };
    mo->u0 = { 0, 2 };
    mo->ord = { 0, 1 };
    mo->rows.resize(qfn::Model::NE);   // as routing() does
    mo->rows[0] = { { 0, .25f } };
    mo->rows[1] = { { 0, .5f } };
    vector<float> out0(qfn::Model::D, 2), out1(qfn::Model::D, 3);
    mo->out = { out0.data(), out1.data() };
    vector<float> output(qfn::Model::D, -1);
    model.hyr = output.data();
    Step step;
    Job* ready = add_job(&step, &cpu, K_ROUTE, 0);
    pipe.cpu_experts(&step, &model, mo, 0, 1, ready);
    step.left = (int)step.jobs.size();
    complete(ready);
    auto take = [&](Job* j) {
        auto& q = pool.q[0][0];
        auto it = std::find_if(q.begin(), q.end(), [j](auto& v) { return v.j == j; });
        assert(it != q.end());
        q.erase(it);
    };

    if (chunks == 1) {
        assert(pool.q[0][0].size() == 1);
        Job* ex = pool.q[0][0].front().j;
        assert(ex->items == 2);
        take(ex);
        complete(ex);
    } else if (mixed) {
        assert(pool.q[0][0].size() == 1);
        Job* gu = pool.q[0][0].front().j;
        assert(gu->items == chunks + 1 && !mo->down[1]);
        for (int i = 0; i < chunks; i++)
            release(mo->down[0]);
        assert(pool.q[0][0].size() == 2 && pool.q[0][0].front().j == mo->down[0]);   // ahead of the whole expert
        take(mo->down[0]);
        complete(mo->down[0]);
        assert(pool.q[0][0].size() == 1);   // no sum before the whole expert is done
        take(gu);
        complete(gu);
        assert(pool.q[0][0].size() == 1 && pool.q[0][0].front().j->items == qfn::Model::RC);
    } else {
        assert(pool.q[0][0].size() == 1);
        Job* gu = pool.q[0][0].front().j;
        take(gu);
        for (int i = 0; i < chunks; i++)
            release(mo->down[0]);
        assert(pool.q[0][0].size() == 1 && pool.q[0][0].front().j == mo->down[0]);
        assert(mo->down[1]->wait == chunks);
        take(mo->down[0]);
        model.reduce_ready(*mo, 1, 0, 0);
        assert(std::all_of(output.begin(), output.end(), [](float v) { return v == -1; }));
        for (int i = 0; i < chunks; i++)
            release(mo->down[1]);
        take(mo->down[1]);
        complete(gu);
        bool early = false;
        for (int k = 0; k < chunks; k++) {
            if (k)
                model.reduce_ready(*mo, 1, 0, k);
            model.reduce_ready(*mo, 1, 1, k);
            early |= k + 1 < chunks && std::any_of(output.begin(), output.end(), [](float v) { return v == 2; });
        }

        assert(early);
        for (auto& c : mo->columns)
            assert(c == 0);
        complete(mo->down[0]);
        complete(mo->down[1]);
    }
    while (!pool.q[0][0].empty()) {
        Job* j = pool.q[0][0].front().j;
        take(j);
        for (int i = 0; i < j->items; i++)
            j->cpu(*j, i);
        complete(j);
    }

    assert(step.left == 0);
    assert(std::all_of(output.begin(), output.end(), [](float v) { return v == 2; }));
    lock_guard lock(g_inbox.mu);
    assert(g_inbox.done.back() == &step);
    g_inbox.done.clear();
}

struct TestGpu : Lane {
    vector<Job*> ready;
    TestGpu() { device = 0; }
    void push(Job* j) override { ready.push_back(j); }
    void start(Job* j) {
        auto it = std::find(ready.begin(), ready.end(), j);
        assert(it != ready.end());
        ready.erase(it);
        launched(j);
    }

    void finish(Job* j) {
        start(j);
        complete(j);
    }
};

void check_upload(int misses, int min_rows, bool resident_first, int tokens) {
    TestGpu gpu;
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    CpuLane cpu(0, "CPU", &pool, 0, 1), io(1, "IO", &pool, 0, 1);
    TensorCache tc;
    ExpertCache cache;
    cache.domains({ &cpu }, 0);
    cache.io = &io;
    cache.full = cache.upload = cache.gate[0].held = true;
    auto& layer = cache.L[0];
    layer.bytes = 64;
    layer.ex = { 0 };
    layer.slot[0] = 0;
    qfn::Model model(tc, nullptr, &cpu, &cache, 0, 1, 1);
    vector<int> ids(tokens * qfn::Model::TOPK), pos(ids.size()), map(qfn::Model::NE), full(qfn::Model::NE);
    vector<float> weights(ids.size(), .1f), input(tokens * qfn::Model::D);
    if (misses & 1) {
        ids[0] = 1;
        pos[0] = -1;
    }

    if (misses & 2)
        for (int i = 1; i <= 8; i++) {
            ids[i] = i <= 4 ? 2 : 3;
            pos[i] = -1;
        }
    model.hids = ids.data();
    model.hpos = pos.data();
    model.hwts = weights.data();
    model.hxf = input.data();
    model.expert_map = map.data();
    model.expert_full = full.data();
    qfn::Pipe pipe;
    Step step;
    Job* route = add_job(&step, &gpu, K_ROUTE, 0);
    Job* combine = pipe.upload_experts(&step, &model, 0, tokens, route, min_rows);
    Job *copy = nullptr, *resident = nullptr;
    for (auto& j : step.jobs) {
        if (j->lane == &gpu && j->kind == K_COPY)
            copy = j.get();
        if (j->lane == &gpu && j->kind == K_EXPERTS)
            resident = j.get();
    }

    auto finish_cpu = [&] {
        Job* j = pool.q[0][0].front().j;
        pool.q[0][0].pop_front();

        // Exercise routing and slot selection; numerical kernels and transfers are checked by goldens.
        if (j->kind == K_ROUTE)
            j->cpu(*j, 0);
        complete(j);
    };

    submit(&step);
    gpu.finish(route);
    if (resident_first)
        gpu.finish(resident);
    else
        gpu.start(resident);
    gpu.finish(copy);
    if (!pool.q[0][0].empty() && pool.q[0][0].front().j->kind == K_ROUTE)
        finish_cpu();
    const bool cpu_miss = (misses & 1) && min_rows > 1;
    if (cpu_miss) {
        assert(std::any_of(pool.q[0][0].begin(), pool.q[0][0].end(), [](auto& v) { return v.j->kind == K_EXPERTS; }));
        assert(std::find(gpu.ready.begin(), gpu.ready.end(), combine) == gpu.ready.end());
    }

    if (!resident_first) {
        while (!pool.q[0][0].empty()) {
            assert(pool.q[0][0].front().j->kind != K_ROUTE);
            finish_cpu();
        }

        assert(layer.slot[0] == 0 && layer.slot[1] == -1 && layer.slot[2] == -1);
        const bool uploads = (misses & 2) || ((misses & 1) && min_rows == 1);
        assert(uploads || tokens > 4 ? gpu.ready.empty() : gpu.ready.size() == 1 && gpu.ready.front() == combine);
        complete(resident);
    }
    while (!pool.q[0][0].empty() || !gpu.ready.empty()) {
        if (!pool.q[0][0].empty())
            finish_cpu();
        else
            gpu.finish(gpu.ready.front());
    }

    assert(step.left == 0 && !cache.gate[0].held);
    assert((layer.slot[3] >= 0) == bool(misses & 2));
    lock_guard lock(g_inbox.mu);
    assert(g_inbox.done.size() == 1 && g_inbox.done.front() == &step);
    g_inbox.done.clear();
}

void check_low_priority() {
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    for (int w = 0; w < 4; w++) {
        pool.serve.push_back({ 0 });
        pool.steal.push_back({});
    }
    assert(pool.pick(0, 2) == -1);   // unresized q[2] returns -1 safely
    pool.q[2].resize(1);
    pool.cap_low(2);
    assert(pool.low_cap == 2);

    CpuLane lane(0, "IO", &pool, 0, 4);
    Step st_dec, st_pre;
    st_pre.prefill = 512;

    Job* j_low = add_job(&st_pre, &lane, K_LOAD, -1);
    j_low->low = true;
    Job* j_low_dec = add_job(&st_dec, &lane, K_LOAD, -1);
    j_low_dec->low = true;
    Job* j_pre = add_job(&st_pre, &lane, K_LOAD, 0);
    Job* j_urg = add_job(&st_pre, &lane, K_LOAD, 0);
    j_urg->urgent = true;
    Job* j_dec = add_job(&st_dec, &lane, K_LOAD, 0);

    lane.push(j_low);
    assert(pool.q[0][0].empty() && pool.q[1][0].empty() && pool.q[2][0].size() == 1 && pool.q[2][0].front().j == j_low);
    assert(pool.pick(0, 0) == -1 && pool.pick(0, 1) == -1 && pool.pick(0, 2) == 0);
    lane.push(j_low_dec);
    assert(pool.q[0][0].empty() && pool.q[2][0].size() == 2 && pool.q[2][0].back().j == j_low_dec);

    lane.push(j_pre);
    lane.push(j_urg);
    lane.push(j_dec);
    assert(pool.q[0][0].size() == 1 && pool.q[0][0].front().j == j_dec);
    assert(pool.q[1][0].size() == 2 && pool.q[1][0].front().j == j_urg && pool.q[1][0].back().j == j_pre);
    assert(pool.pick(0, 0) == 0 && pool.pick(0, 1) == 0 && pool.pick(0, 2) == 0);

    for (int w = 0; w < 4; w++)
        assert((w >= (int)pool.serve.size() - pool.low_cap) == (w >= 2));

    pool.cap_low(0);
    assert(pool.low_cap == INT_MAX);
}

void stop_pool(CpuPool& pool) {
    {
        lock_guard l(pool.mu);
        pool.quit = true;
    }
    pool.cv.notify_all();
    for (auto& t : pool.th)
        if (t.joinable())
            t.join();
    pool.th.clear();
}

template <class Pred> void wait_ok(condition_variable& cv, unique_lock<mutex>& lk, Pred pred, const char* what) {
    if (!cv.wait_for(lk, std::chrono::seconds(10), pred)) {
        fprintf(stderr, "check_expert_schedule: timed out waiting for %s\n", what);
        std::abort();
    }
}

void check_low_priority_live() {
    // 1. Live 4-worker pool with cap_low(2): class-0 and class-1 jobs complete even while all 2 class-2 workers block
    {
        Step st_low, st_dec, st_pre;
        st_low.prefill = 512;
        st_pre.prefill = 512;
        CpuLane io(0, "IO", 4);
        io.pool->cap_low(2);

        mutex gmu;
        condition_variable gcv;
        int in_low = 0, cur_low = 0, max_low = 0, done_low = 0, done_dec = 0, done_pre = 0;
        bool release_low = false;

        Job* j_low = add_job(&st_low, &io, K_LOAD, -1);
        j_low->low = true;
        j_low->items = 4;
        j_low->cpu = [&](Job&, int) {
            unique_lock lk(gmu);
            if (++cur_low > max_low)
                max_low = cur_low;
            in_low++;
            gcv.notify_all();
            wait_ok(gcv, lk, [&] { return release_low; }, "release_low");
            cur_low--;
            done_low++;
            gcv.notify_all();
        };

        Job* j_dec = add_job(&st_dec, &io, K_LOAD, 0);
        j_dec->items = 2;
        j_dec->cpu = [&](Job&, int) {
            lock_guard lk(gmu);
            done_dec++;
            gcv.notify_all();
        };

        Job* j_pre = add_job(&st_pre, &io, K_LOAD, 0);
        j_pre->items = 2;
        j_pre->cpu = [&](Job&, int) {
            lock_guard lk(gmu);
            done_pre++;
            gcv.notify_all();
        };

        st_low.left = 1;
        io.push(j_low);
        {
            unique_lock lk(gmu);
            wait_ok(gcv, lk, [&] { return in_low == 2; }, "in_low == 2");
        }

        // both class-2 workers are blocked in j_low; classes 0 and 1 must still finish immediately on workers 0..1
        st_dec.left = 1;
        st_pre.left = 1;
        io.push(j_dec);
        io.push(j_pre);
        {
            unique_lock lk(gmu);
            wait_ok(gcv, lk, [&] { return done_dec == 2 && done_pre == 2; }, "class 0/1 completion");
            assert(max_low == 2 && in_low == 2);
            release_low = true;
        }
        gcv.notify_all();
        {
            unique_lock lk(g_inbox.mu);
            wait_ok(g_inbox.cv, lk, [&] { return g_inbox.done.size() == 3; }, "3 completed steps");
            g_inbox.done.clear();
        }
        stop_pool(*io.pool);
        assert(max_low == 2 && done_low == 4 && done_dec == 2 && done_pre == 2);
        assert(st_low.left == 0 && st_dec.left == 0 && st_pre.left == 0);
    }

    // 2. Live 1-worker pool serving all 3 classes: strict dispatch order class 0 > class 1 urgent > class 1 > class 2
    {
        Step st_blk, st_c2, st_c1, st_c1u, st_c0;
        st_c2.prefill = 512;
        st_c1.prefill = 512;
        st_c1u.prefill = 512;
        CpuLane io1(1, "IO1", 1);
        io1.pool->cap_low(1);

        mutex bmu;
        condition_variable bcv;
        bool entered = false, go = false;
        vector<int> order;

        Job* j_blk = add_job(&st_blk, &io1, K_LOAD, 0);
        j_blk->cpu = [&](Job&, int) {
            unique_lock lk(bmu);
            entered = true;
            bcv.notify_all();
            wait_ok(bcv, lk, [&] { return go; }, "go");
        };

        auto make_rec = [&](Step& st, int tag, bool urgent, bool low) {
            Job* j = add_job(&st, &io1, K_LOAD, 0);
            j->urgent = urgent;
            j->low = low;
            j->cpu = [&, tag](Job&, int) {
                lock_guard lk(bmu);
                order.push_back(tag);
            };
            st.left = 1;
            return j;
        };

        st_blk.left = 1;
        io1.push(j_blk);
        {
            unique_lock lk(bmu);
            wait_ok(bcv, lk, [&] { return entered; }, "blocker entry");
        }

        // queue in reverse priority while worker 0 is held inside j_blk
        io1.push(make_rec(st_c2, 2, false, true));
        io1.push(make_rec(st_c1, 1, false, false));
        io1.push(make_rec(st_c1u, 10, true, false));
        io1.push(make_rec(st_c0, 0, false, false));
        {
            lock_guard lk(bmu);
            go = true;
        }
        bcv.notify_all();
        {
            unique_lock lk(g_inbox.mu);
            wait_ok(g_inbox.cv, lk, [&] { return g_inbox.done.size() == 5; }, "5 completed steps");
            g_inbox.done.clear();
        }
        stop_pool(*io1.pool);
        assert((order == vector<int>{ 0, 10, 1, 2 }));
    }
}

void check_promote(bool layer_balanced, int max_swaps) {
    TestGpu gpu;
    vector<Lane*> gpus = { &gpu };
    CpuPool pool;
    pool.q[0].resize(1);
    pool.q[1].resize(1);
    CpuLane io(0, "IO", &pool, 0, 1);
    ExpertCache cache;
    cache.layer_balanced = layer_balanced;
    cache.domains({ &io }, 16u << 20);
    const size_t bytes = 2 * ExpertCache::FF + ExpertCache::D;
    const size_t stride = (bytes + 4095) / 4096 * 4096;
    vector<uint8_t> slab(4 * stride), ring(ExpertCache::RING * stride);
    vector<int> dslot(ExpertCache::NE, -1);
    vector<int64_t> patch(4 * ExpertCache::PB);
    cache.ring = ring.data();
    cache.patch = { patch.data() };
    for (int l = 0; l < 6; l++) {
        auto& y = cache.L[l];
        y.gpu = 0;
        y.ldg = y.ldd = 1;
        y.bytes = stride;
        y.slab = slab.data();
        y.dslot = dslot.data();
        y.ex = { 0, 1, -1, -1 };
        y.slot[0] = 0;
        y.slot[1] = 1;
        y.spares = { 2, 3 };
        cache.w[l] = 1;
        cache.rec[l * ExpertCache::NE + 0] = 1;
        cache.rec[l * ExpertCache::NE + 1] = 1;
        cache.rec[l * ExpertCache::NE + 2] = 20 + l;
        cache.rec[l * ExpertCache::NE + 3] = 18 + l;
        for (int e : { 2, 3 })
            cache.dram[0]->put((uint64_t)l * ExpertCache::NE + e, make_shared<fio::BlobLru::Bytes>(bytes));
    }

    Step* s = cache.plan_promote(&io, gpus, 1, max_swaps);
    if (max_swaps <= 0) {
        assert(!s && cache.n_promo == 0);
        return;
    }

    const int expect = std::min(12, max_swaps);
    assert(s && (int)cache.n_promo == expect);
    vector<uint64_t> promoted, kept;
    for (int l = 0; l < 6; l++)
        for (int e : { 2, 3 })
            (cache.L[l].slot[e] >= 0 ? promoted : kept).push_back((uint64_t)l * ExpertCache::NE + e);
    assert((int)promoted.size() == expect && (int)kept.size() == 12 - expect);

    Job* pj = nullptr;
    int ups = 0, er_jobs = 0;
    for (auto& j : s->jobs) {
        if (j->lane == &gpu && j->kind == K_LOAD)
            pj = j.get();
        if (j->lane == &gpu && j->kind == K_COPY && j->stream == 1)
            ups++;
        if (j->lane == &io && j->kind == K_COPY && j->layer == -1) {
            assert(j->urgent);
            er_jobs++;
        }
    }
    assert(pj && ups == expect && er_jobs == (layer_balanced ? 1 : 0));

    submit(s);
    while (!pool.q[0][0].empty() || std::any_of(gpu.ready.begin(), gpu.ready.end(), [pj](Job* j) { return j != pj; })) {
        if (!pool.q[0][0].empty()) {
            Job* j = pool.q[0][0].front().j;
            pool.q[0][0].pop_front();
            j->cpu(*j, 0);
            complete(j);
        } else {
            auto it = std::find_if(gpu.ready.begin(), gpu.ready.end(), [pj](Job* j) { return j != pj; });
            gpu.finish(*it);
        }
    }

    assert(pool.q[0][0].empty() && gpu.ready.size() == 1 && gpu.ready.front() == pj);
    for (uint64_t k : promoted)
        assert(bool(cache.dram[0]->find(k)) == layer_balanced);
    gpu.finish(pj);
    if (layer_balanced) {
        assert(pool.q[0][0].size() == 1 && pool.q[0][0].front().j->urgent);
        Job* er = pool.q[0][0].front().j;
        pool.q[0][0].pop_front();
        er->cpu(*er, 0);
        complete(er);
    }

    assert(pool.q[0][0].empty() && gpu.ready.empty() && s->left == 0);
    for (uint64_t k : promoted)
        assert(!cache.dram[0]->find(k));
    for (uint64_t k : kept)
        assert(cache.dram[0]->find(k) != nullptr);
    {
        lock_guard lock(g_inbox.mu);
        assert(g_inbox.done.size() == 1 && g_inbox.done.front() == s);
        g_inbox.done.clear();
    }
    delete s;
}

int main() {
    g_glue = glue_base();
    for (int chunks : { 1, 2, 5, 10 })
        check(chunks);
    check(3, true);
    for (int misses = 0; misses < 4; misses++)
        for (int min_rows : { 1, 2 })
            for (bool resident_first : { false, true })
                for (int tokens : { 2, 4, 8 })
                    check_upload(misses, min_rows, resident_first, tokens);
    check_low_priority();
    check_low_priority_live();
    check_promote(false, ExpertCache::PB);
    check_promote(true, ExpertCache::PACE);
    check_promote(true, 0);
    puts("Expert scheduling: independent CPU phases, CPU/GPU overlap, promotion pacing, safe slot reuse and class-2 low priority passed.");
}
