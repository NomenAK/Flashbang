#include "../cuda/fbcu.h"
#include "../rt/ops.h"
#include "../model/qwen-3.8-flash-next.h"
#include "../model/qwen-4-35b-a3b.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        auto e = (x);                                                                                                                      \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
#define CHECK(x)                                                                                                                           \
    do {                                                                                                                                   \
        if (!(x)) {                                                                                                                        \
            fprintf(stderr, "failed: %s, line %d\n", #x, __LINE__);                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
using S = qfn::Flash;   // the shape the QFN ops are checked at
constexpr int D = S::D, DR = S::DR, NE = S::NE;
vector<void*> allocations;
template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    allocations.push_back(p);
    return p;
}
template <class T> vector<T> read(const T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class T> void equal(const T* a, const T* b, size_t n) {
    auto x = read(a, n), y = read(b, n);
    CHECK(!memcmp(x.data(), y.data(), n * sizeof(T)));
}
void fill(float* p, size_t n) {
    vector<float> v(n);
    for (size_t i = 0; i < n; i++)
        v[i] = (int((i * 17 + i / 13) % 293) - 146) / 32.f;
    CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice));
}
template <class F> float time_graph(cudaStream_t st, F f) {
    cudaGraph_t graph;
    cudaGraphExec_t ex;
    cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 32; i++)
        f();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&ex, graph, nullptr, nullptr, 0));
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++)
        CK(cudaGraphLaunch(ex, st));
    float best = 1e9;
    for (int trial = 0; trial < 3; trial++) {
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < 30; i++)
            CK(cudaGraphLaunch(ex, st));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms * 1000 / (30 * 32));
    }

    CK(cudaGraphExecDestroy(ex));
    CK(cudaGraphDestroy(graph));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

// the abliteration's edits against the host's, for widths and numbers of directions
void edits() {
    const cudaStream_t st = cudaStreamPerThread;
    abliterated = true;
    for (int D : { 2048, 3000, 5120, 8192 })
        for (int k = 1; k <= 4; k++) {
            const int T = 3, ld = D + 64;
            auto y = alloc<float>(T * ld), b = alloc<float>(k * D);
            fill(y, T * ld);
            fill(b, k * D);
            const auto y0 = read(y, T * ld), hb = read(b, k * D);
            op_edit(y, ld, { b, k }, T, D, st);
            CK(cudaStreamSynchronize(st));
            const auto y1 = read(y, T * ld);

            for (int t = 0; t < T; t++) {
                vector<double> want(y0.begin() + t * ld, y0.begin() + (t + 1) * ld);
                double most = 0;
                for (int j = 0; j < k; j++) {
                    double d = 0;
                    for (int i = 0; i < D; i++)
                        d += (double)hb[j * D + i] * y0[t * ld + i];
                    for (int i = 0; i < D; i++)
                        want[i] -= d * hb[j * D + i];
                    most = std::max(most, std::abs(d));
                }

                for (int i = 0; i < ld; i++)
                    if (std::abs(y1[t * ld + i] - want[i]) > 1e-4 * (1 + most)) {
                        fprintf(stderr, "edit D %d k %d: row %d element %d is %g, not %g\n", D, k, t, i, y1[t * ld + i], want[i]);
                        exit(1);
                    }
            }
        }
    abliterated = false;
    printf("edits match the host's\n");
}

// op_gr_down and op_gr_up against the ops they replace, at the 35B's shape
void gr_reads(int device) {
    using S = qfn::A3B;
    constexpr int D = S::D, DR = S::DR, HR = S::HR, NB = S::NB, TM = 16;
    const int q8 = 10;   // fb::T_Q8_0
    const cudaStream_t st = cudaStreamPerThread;   // fbcu's
    auto weights = [](int n, int k) {
        vector<uint8_t> v((size_t)n * k / 32 * 34 + 16);
        for (size_t b = 0; b + 34 <= v.size(); b += 34) {
            const uint16_t s = 0x1000 + rand() % 0x800;   // an f16 scale
            memcpy(&v[b], &s, 2);
            for (int i = 2; i < 34; i++)
                v[b + i] = (uint8_t)(rand() % 255 - 127);
        }

        auto p = alloc<uint8_t>(v.size());
        CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice));
        return p;
    };

    cu_init();
    const uint8_t *W = weights(HR, DR), *Wi = weights(NB, DR), *Wu = weights(DR, HR);
    auto R = alloc<float>(TM * DR), w = alloc<float>(DR), G = alloc<float>(TM * DR);
    fill(R, TM * DR);
    fill(w, DR);
    CuAct act{ alloc<int8_t>(TM * DR), alloc<float>(TM * DR / 32), alloc<float>(TM * DR / 16) };
    float *Rh[2], *a[2], *s[2], *x[2];
    for (int i = 0; i < 2; i++) {
        Rh[i] = alloc<float>(TM * DR);
        a[i] = alloc<float>(TM * HR);
        s[i] = alloc<float>(TM * NB);
        x[i] = alloc<float>(TM * D);
    }

    for (int T = 1; T <= TM; T++) {
        auto read_old = [&] {
            op_rms(R, D, Rh[0], D, w, NB, T * NB, D, 1e-6f, st);
            cu_quant(q8, Rh[0], T, DR, act);
            cu_gemm(q8, W, DR / 32 * 34, act, a[0], T, HR, DR, CU_GEMV);
            cu_gemm(q8, Wi, DR / 32 * 34, act, s[0], T, NB, DR, CU_GEMV);
            op_silu_scale(a[0], (size_t)T * HR, 1.0f / NB, st);
            cu_quant(q8, a[0], T, HR, act);
            cu_gemm(q8, Wu, HR / 32 * 34, act, G, T, DR, HR, CU_GEMV);
            op_gr_mix<S>(G, Rh[0], x[0], T, st, s[0]);
        };

        auto read_new = [&] {
            op_gr_down<S>(R, w, W, Wi, 1e-6f, Rh[1], act.q, act.s, a[1], s[1], T, st);
            op_gr_up<S>(Wu, a[1], Rh[1], x[1], T, st);
        };

        read_old();
        read_new();
        CK(cudaStreamSynchronize(st));
        equal(Rh[0], Rh[1], T * DR);
        equal(a[0], a[1], T * HR);
        equal(s[0], s[1], T * NB);
        equal(x[0], x[1], T * D);
        if (!(T & (T - 1))) {
            const float ta = time_graph(st, read_old), tb = time_graph(st, read_new);
            printf("GPU%d T=%3d exact; GR read %.2f -> %.2f us\n", device, T, ta, tb);
            fflush(stdout);
        }
    }

    for (void* p : allocations)
        CK(cudaFree(p));
    allocations.clear();
}

int main() {
    int devices;
    CK(cudaGetDeviceCount(&devices));
    for (int device = 0; device < devices; device++) {
        CK(cudaSetDevice(device));
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        for (int T : { 1, 2, 4, 8, 16, 17, 64, 256, 1024 }) {
            const int A = T * 10;
            auto lg = alloc<float>(T * NE), weights = alloc<float>(A), weights2 = alloc<float>(A);
            auto ids = alloc<int>(A), ids2 = alloc<int>(A), slot = alloc<int>(NE);
            auto ng = alloc<int>(1), ng2 = alloc<int>(1), gs = alloc<int>(NE), gs2 = alloc<int>(NE);
            auto off = alloc<int>(NE + 1), off2 = alloc<int>(NE + 1), rows = alloc<int>(A), rows2 = alloc<int>(A);
            auto pos = alloc<int>(A), pos2 = alloc<int>(A), miss = alloc<int>(1), miss2 = alloc<int>(1);
            auto route_old = [&] {
                op_topk<S>(lg, T, ids, weights, st);
                op_moe_plan<S>(ids, slot, T, ng, gs, off, rows, pos, miss, st);
            };

            auto route_new = [&] { op_route<S>(lg, T, ids2, weights2, slot, ng2, gs2, off2, rows2, pos2, miss2, st); };
            for (int pattern = 0; pattern < 3; pattern++) {
                vector<int> slots(NE);
                for (int e = 0; e < NE; e++)
                    slots[e] = pattern == 0 || (pattern == 1 && e % 3 == 0) ? -1 : NE - 1 - e;
                CK(cudaMemcpy(slot, slots.data(), NE * 4, cudaMemcpyHostToDevice));
                if (pattern == 0)
                    CK(cudaMemset(lg, 0, T * NE * 4));
                else
                    fill(lg, T * NE);
                route_old();
                route_new();
                CK(cudaStreamSynchronize(st));
                equal(ids, ids2, A);
                equal(weights, weights2, A);
                equal(ng, ng2, 1);
                equal(miss, miss2, 1);
                int groups = read(ng, 1)[0];
                equal(gs, gs2, groups);
                equal(off, off2, groups + 1);
                auto ii = read(ids2, A), pp = read(pos2, A), rr = read(rows2, A), oo = read(off2, groups + 1), gg = read(gs2, groups);
                vector<int> used(A), last(NE, -1);   // (a group's rows in token order)
                for (int i = 0; i < A; i++) {
                    if (slots[ii[i]] < 0) {
                        CHECK(pp[i] == -1);
                        continue;
                    }

                    CHECK(pp[i] >= 0 && pp[i] < oo.back() && !used[pp[i]]++);
                    CHECK(pp[i] > last[ii[i]]);
                    last[ii[i]] = pp[i];
                    CHECK(rr[pp[i]] == i / 10);
                    int g = int(std::upper_bound(oo.begin(), oo.end(), pp[i]) - oo.begin()) - 1;
                    CHECK(gg[g] == slots[ii[i]]);
                }
            }

            float route_a = time_graph(st, route_old), route_b = time_graph(st, route_new);
            auto raw = alloc<float>(T * 4), gate = alloc<float>(T * 4), y = alloc<float>(T * D), x = alloc<float>(T * D);
            auto G = alloc<float>(T * DR), Rh = alloc<float>(T * DR);
            auto residual = alloc<float>(T * DR), result = alloc<float>(T * DR);
            auto yr = alloc<float>(T * D), yg = alloc<float>(T * D), ys = alloc<float>(T * D), shared = alloc<float>(T);
            auto half = alloc<uint16_t>(T * D);
            fill(raw, T * 4);
            fill(y, T * D);
            fill(yr, T * D);
            fill(yg, T * D);
            fill(ys, T * D);
            fill(shared, T);
            fill(G, T * DR);
            fill(Rh, T * DR);
            CK(cudaMemcpy(gate, raw, T * 4 * 4, cudaMemcpyDeviceToDevice));
            auto mix_old = [&] {
                op_gr_mix<S>(G, Rh, y, T, st);
                op_gr_inject<S>(gate, T, st);
            };

            auto mix_new = [&] { op_gr_mix<S>(G, Rh, x, T, st, raw); };
            mix_old();
            mix_new();
            CK(cudaStreamSynchronize(st));
            equal(x, y, T * D);
            equal(raw, gate, T * 4);
            float mix_a = time_graph(st, mix_old), mix_b = time_graph(st, mix_new);
            fill(raw, T * 4);
            auto dirs = alloc<float>(2 * D);
            fill(dirs, 2 * D);
            const Edit edit{ dirs, 2 };
            for (int format : { 0, 1, 2 })
                for (int cpu : { 0, 1 })
                    for (int gpu : { 0, 1 }) {
                        CK(cudaMemcpy(miss, &cpu, 4, cudaMemcpyHostToDevice));
                        const void* host = yr;
                        if (format) {
                            op_to_half(yr, half, T * D, format == 2, st);
                            host = half;
                        }

                        fill(residual, T * DR);
                        fill(result, T * DR);
                        CK(cudaMemcpy(gate, raw, T * 4 * 4, cudaMemcpyDeviceToDevice));
                        op_gr_inject<S>(gate, T, st);
                        op_moe_combine<S>(y, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st);
                        op_gr_write<S>(residual, gate, y, T, st);
                        op_moe_combine<S>(nullptr, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st, result, gate);
                        CK(cudaStreamSynchronize(st));
                        equal(residual, result, T * DR);

                        abliterated = true;
                        op_moe_combine<S>(y, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st);
                        op_gr_write<S>(residual, gate, y, T, st, edit);
                        op_edit(y, D, edit, T, D, st);
                        op_gr_write<S>(result, gate, y, T, st);
                        CK(cudaStreamSynchronize(st));
                        equal(residual, result, T * DR);
                        op_gr_write<S>(residual, gate, y, T, st);
                        op_moe_combine<S>(nullptr, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st, result, gate, edit);
                        CK(cudaStreamSynchronize(st));
                        equal(residual, result, T * DR);
                        abliterated = false;
                    }
            auto combine_old = [&] {
                op_moe_combine<S>(y, yr, 0, miss, yg, ys, shared, T, st);
                op_gr_write<S>(residual, gate, y, T, st);
            };

            auto combine_new = [&] { op_moe_combine<S>(nullptr, yr, 0, miss, yg, ys, shared, T, st, result, gate, edit); };
            float combine_a = time_graph(st, combine_old), combine_b = time_graph(st, combine_new);
            abliterated = true;
            float combine_e = time_graph(st, combine_new);
            abliterated = false;
            printf("GPU%d T=%3d exact; route %.2f -> %.2f us; mix/inject %.2f -> %.2f us; combine/write %.2f -> %.2f us, %.2f abliterated\n",
                   device, T, route_a, route_b, mix_a, mix_b, combine_a, combine_b, combine_e);
            fflush(stdout);
            for (void* p : allocations)
                CK(cudaFree(p));
            allocations.clear();
        }

        gr_reads(device);
        edits();
        CK(cudaStreamDestroy(st));
    }
}
