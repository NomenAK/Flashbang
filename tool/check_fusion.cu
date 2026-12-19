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

        // fbcu bit-identity checks: cu_gemv_multi, k_gemv_q8_k768, k_gemv_g_mxfp4_k768 (including fp4_lut4)
        {
            const int q8 = 10, mxfp4 = 12;   // fb::T_Q8_0, fb::T_MXFP4
            // 1. cu_gemv_multi vs 4x cu_gemm (Q8_0, K=3072, M in {1, 2, 4})
            const int K = 3072, Ns[4] = { 128, 256, 64, 192 };
            const size_t ldw = (size_t)(K / 32) * 34;
            uint8_t* W[4];
            float *C1[4], *C2[4];
            for (int i = 0; i < 4; i++) {
                W[i] = alloc<uint8_t>((size_t)Ns[i] * ldw + 16);
                vector<uint8_t> hw((size_t)Ns[i] * ldw + 16);
                for (size_t j = 0; j < hw.size(); j++)
                    hw[j] = (uint8_t)((j * 131 + i * 37 + (j >> 5)) & 0xff);
                for (int r = 0; r < Ns[i]; r++)
                    for (int b = 0; b < K / 32; b++) {
                        uint16_t h = 0x3400 + ((r * 7 + b + i) & 0x3ff);   // valid small f16 scales
                        memcpy(&hw[(size_t)r * ldw + b * 34], &h, 2);
                    }
                CK(cudaMemcpy(W[i], hw.data(), hw.size(), cudaMemcpyHostToDevice));
                C1[i] = alloc<float>(4 * Ns[i]);
                C2[i] = alloc<float>(4 * Ns[i]);
            }
            float* X = alloc<float>(4 * K);
            fill(X, 4 * K);
            CuAct act{ alloc<int8_t>(4 * K), alloc<float>(4 * K / 32), alloc<float>(4 * K / 16) };
            for (int M : { 1, 2, 4 }) {
                cu_quant(q8, X, M, K, act);
                CuMats ms{};
                for (int i = 0; i < 4; i++) {
                    cu_gemm(q8, W[i], ldw, act, C1[i], M, Ns[i], K, CU_GEMV);
                    ms.W[i] = W[i], ms.C[i] = C2[i], ms.N[i] = Ns[i];
                }
                CHECK(cu_gemv_multi(q8, ms, ldw, act, M, K));
                CK(cudaStreamSynchronize(cudaStreamPerThread));
                for (int i = 0; i < 4; i++)
                    equal(C1[i], C2[i], (size_t)M * Ns[i]);
            }

            // 2. k_gemv_q8_k768 (N=256, N%8==0) vs fallback k_gemv<T_Q8_0> (N=260, N%8!=0) on first 256 rows
            const int K7 = 768, N256 = 256, N260 = 260;
            const size_t ldq = 816, ldm = 408;
            uint8_t* Wq = alloc<uint8_t>((size_t)N260 * ldq + 16);
            vector<uint8_t> hwq((size_t)N260 * ldq + 16);
            for (size_t j = 0; j < hwq.size(); j++)
                hwq[j] = (uint8_t)((j * 73 + (j >> 4)) & 0xff);
            for (int r = 0; r < N260; r++)
                for (int b = 0; b < 24; b++) {
                    uint16_t h = 0x3400 + ((r * 11 + b) & 0x3ff);
                    memcpy(&hwq[(size_t)r * ldq + b * 34], &h, 2);
                }
            CK(cudaMemcpy(Wq, hwq.data(), hwq.size(), cudaMemcpyHostToDevice));
            float *Cq1 = alloc<float>(4 * N256), *Cq2 = alloc<float>(4 * N260);
            for (int M : { 1, 2, 4 }) {
                cu_quant(q8, X, M, K7, act);
                cu_gemm(q8, Wq, ldq, act, Cq1, M, N256, K7, CU_GEMV);
                cu_gemm(q8, Wq, ldq, act, Cq2, M, N260, K7, CU_GEMV);
                CK(cudaStreamSynchronize(cudaStreamPerThread));
                auto a = read(Cq1, (size_t)M * N256), b = read(Cq2, (size_t)M * N260);
                for (int m = 0; m < M; m++)
                    CHECK(!memcmp(&a[m * N256], &b[m * N260], N256 * sizeof(float)));
            }

            // 3. k_gemv_g_mxfp4_k768 (N=256, N%16==0) vs fallback k_gemv_g<T_MXFP4, 2> (N=264, N%16!=0), group sizes 1, 2, 3, 6
            const int N264 = 264, NG = 4, Rtot = 12;
            const size_t wstr = ((size_t)N264 * ldm + 4095) & ~(size_t)4095;
            uint8_t* Wm = alloc<uint8_t>(NG * wstr + 16);
            vector<uint8_t> hwm(NG * wstr + 16);
            for (size_t j = 0; j < hwm.size(); j++)
                hwm[j] = (uint8_t)((j * 197 + (j >> 3)) & 0xff);
            for (int g = 0; g < NG; g++)
                for (int r = 0; r < N264; r++)
                    for (int b = 0; b < 24; b++)
                        hwm[(size_t)g * wstr + (size_t)r * ldm + b * 17] = (uint8_t)(120 + ((g * 5 + r + b) & 15));
            CK(cudaMemcpy(Wm, hwm.data(), hwm.size(), cudaMemcpyHostToDevice));
            float* Xm = alloc<float>(Rtot * K7);
            fill(Xm, Rtot * K7);
            CuAct actm{ alloc<int8_t>(Rtot * K7), alloc<float>(Rtot * K7 / 32), alloc<float>(Rtot * K7 / 16) };
            cu_quant(mxfp4, Xm, Rtot, K7, actm);
            int h_ng = NG, h_gs[4] = { 2, 0, 3, 1 }, h_off[5] = { 0, 1, 3, 6, 12 }, h_rows[12] = { 5, 1, 9, 0, 4, 11, 2, 7, 3, 8, 6, 10 };
            int *dng = alloc<int>(1), *dgs = alloc<int>(4), *doff = alloc<int>(5), *drows = alloc<int>(12);
            CK(cudaMemcpy(dng, &h_ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgs, h_gs, sizeof(h_gs), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(doff, h_off, sizeof(h_off), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drows, h_rows, sizeof(h_rows), cudaMemcpyHostToDevice));
            float *Cm1 = alloc<float>(Rtot * N256), *Cm2 = alloc<float>(Rtot * N264);
            cu_gemv_grouped(mxfp4, Wm, ldm, wstr, dng, dgs, doff, drows, NG, actm, Cm1, N256, K7);
            cu_gemv_grouped(mxfp4, Wm, ldm, wstr, dng, dgs, doff, drows, NG, actm, Cm2, N264, K7);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            auto am = read(Cm1, (size_t)Rtot * N256), bm = read(Cm2, (size_t)Rtot * N264);
            for (int r = 0; r < Rtot; r++)
                CHECK(!memcmp(&am[r * N256], &bm[r * N264], N256 * sizeof(float)));
            // 4. k_gemv_g_mxfp4_k4096 (N=256, N%8==0) vs fallback k_gemv_g<T_MXFP4, 1> (N=260, N%8!=0)
            const int K4 = 4096;
            const size_t ldm4 = 2176, wstr4 = ((size_t)N260 * ldm4 + 4095) & ~(size_t)4095;
            uint8_t* Wm4 = alloc<uint8_t>(NG * wstr4 + 16);
            vector<uint8_t> hwm4(NG * wstr4 + 16);
            for (size_t j = 0; j < hwm4.size(); j++)
                hwm4[j] = (uint8_t)((j * 179 + (j >> 4)) & 0xff);
            for (int g = 0; g < NG; g++)
                for (int r = 0; r < N260; r++)
                    for (int b = 0; b < 128; b++)
                        hwm4[(size_t)g * wstr4 + (size_t)r * ldm4 + b * 17] = (uint8_t)(120 + ((g * 3 + r + b) & 15));
            CK(cudaMemcpy(Wm4, hwm4.data(), hwm4.size(), cudaMemcpyHostToDevice));
            float* Xm4 = alloc<float>(Rtot * K4);
            fill(Xm4, Rtot * K4);
            CuAct actm4{ alloc<int8_t>(Rtot * K4), alloc<float>(Rtot * K4 / 32), alloc<float>(Rtot * K4 / 16) };
            cu_quant(mxfp4, Xm4, Rtot, K4, actm4);
            float *Cm4a = alloc<float>(Rtot * N256), *Cm4b = alloc<float>(Rtot * N260);
            cu_gemv_grouped(mxfp4, Wm4, ldm4, wstr4, dng, dgs, doff, nullptr, NG, actm4, Cm4a, N256, K4);
            cu_gemv_grouped(mxfp4, Wm4, ldm4, wstr4, dng, dgs, doff, nullptr, NG, actm4, Cm4b, N260, K4);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            auto am4 = read(Cm4a, (size_t)Rtot * N256), bm4 = read(Cm4b, (size_t)Rtot * N260);
            for (int r = 0; r < Rtot; r++)
                CHECK(!memcmp(&am4[r * N256], &bm4[r * N260], N256 * sizeof(float)));
            printf("GPU%d fbcu exact (cu_gemv_multi, k_gemv_q8_k768, k_gemv_g_mxfp4_k768/k4096)\n", device);

            // 5. MXFP4 grouped MMA: bit-identical whether gmax is the group count (10) or a looser bound (20), and matches
            // cu_gemv_grouped across group sizes {5, 16, 17, 32, 33, 64, 65, 130, 150, 175}
            const int NGm = 10, gm_sz[10] = { 5, 16, 17, 32, 33, 64, 65, 130, 150, 175 };
            int gm_off[11] = { 0 }, gm_gs[10] = { 3, 7, 1, 5, 0, 6, 2, 4, 9, 8 };
            for (int g = 0; g < NGm; g++)
                gm_off[g + 1] = gm_off[g] + gm_sz[g];
            const int Rmg = gm_off[NGm];
            const size_t wstr_mg = ((size_t)N256 * ldm + 4095) & ~(size_t)4095;
            uint8_t* Wmg = alloc<uint8_t>(NGm * wstr_mg + 16);
            vector<uint8_t> hwmg(NGm * wstr_mg + 16);
            for (size_t j = 0; j < hwmg.size(); j++)
                hwmg[j] = (uint8_t)((j * 151 + (j >> 5)) & 0xff);
            for (int g = 0; g < NGm; g++)
                for (int r = 0; r < N256; r++)
                    for (int b = 0; b < 24; b++)
                        hwmg[(size_t)g * wstr_mg + (size_t)r * ldm + b * 17] = (uint8_t)(122 + ((g * 7 + r + b) & 7));
            CK(cudaMemcpy(Wmg, hwmg.data(), hwmg.size(), cudaMemcpyHostToDevice));
            float* Xmg = alloc<float>((size_t)Rmg * K7);
            fill(Xmg, (size_t)Rmg * K7);
            CuAct actmg{ alloc<int8_t>((size_t)Rmg * K7), alloc<float>((size_t)Rmg * K7 / 32), nullptr };
            cu_quant(mxfp4, Xmg, Rmg, K7, actmg, CU_GROUPED);
            int *dngm = alloc<int>(1), *dgsm = alloc<int>(NGm), *doffm = alloc<int>(NGm + 1);
            int* dtiles = alloc<int>(cu_mma_tiles_ints(20, Rmg));
            CK(cudaMemcpy(dngm, &NGm, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgsm, gm_gs, sizeof(gm_gs), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(doffm, gm_off, sizeof(gm_off), cudaMemcpyHostToDevice));
            float *Cmg10 = alloc<float>((size_t)Rmg * N256), *Cmg20 = alloc<float>((size_t)Rmg * N256),
                  *Cref = alloc<float>((size_t)Rmg * N256);
            cu_mma_tiles(mxfp4, K7, dngm, doffm, 10, dtiles);
            cu_mma_grouped(mxfp4, Wmg, ldm, wstr_mg, dtiles, dgsm, doffm, nullptr, 10, Rmg, actmg, Cmg10, N256, K7);
            cu_mma_tiles(mxfp4, K7, dngm, doffm, 20, dtiles);
            cu_mma_grouped(mxfp4, Wmg, ldm, wstr_mg, dtiles, dgsm, doffm, nullptr, 20, Rmg, actmg, Cmg20, N256, K7);
            cu_gemv_grouped(mxfp4, Wmg, ldm, wstr_mg, dngm, dgsm, doffm, nullptr, NGm, actmg, Cref, N256, K7);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            equal(Cmg10, Cmg20, (size_t)Rmg * N256);
            auto v_mma = read(Cmg20, (size_t)Rmg * N256), v_ref = read(Cref, (size_t)Rmg * N256);
            double max_abs = 0, max_ref = 0;
            for (size_t i = 0; i < v_mma.size(); i++) {
                max_abs = std::max(max_abs, fabs((double)v_mma[i] - v_ref[i]));
                max_ref = std::max(max_ref, fabs((double)v_ref[i]));
            }
            CHECK(max_abs / std::max(max_ref, 1e-30) < 1e-4);
            printf("GPU%d fbcu exact (MXFP4 grouped MMA, gmax 10 vs 20, rel %.2e)\n", device, max_abs / std::max(max_ref, 1e-30));
            for (void* p : allocations)
                CK(cudaFree(p));
            allocations.clear();
        }

        // exhaustive fp4_lut4 check: all 2^16 4-nibble words (random high nibbles) through MXFP4 and NVFP4 vs host E2M1
        {
            static constexpr int fp4_ref[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
            const int mxfp4 = 12, nvfp4 = 13, Nf = 2048, Kf = 256;
            vector<int8_t> haq(Kf);
            for (int k = 0; k < Kf; k++) {
                const int v = (k * 73 + 19) % 201 - 100;
                haq[k] = (int8_t)(v ? v : 1);
            }
            vector<float> has(Kf / 16, 1.f);
            CuAct actf{ alloc<int8_t>(Kf), alloc<float>(Kf / 16), nullptr };
            CK(cudaMemcpy(actf.q, haq.data(), Kf, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(actf.s, has.data(), has.size() * sizeof(float), cudaMemcpyHostToDevice));
            const size_t ldm = (size_t)(Kf / 32) * 17, ldn = (size_t)(Kf / 64) * 36;
            vector<uint8_t> hwm((size_t)Nf * ldm, 0), hwn((size_t)Nf * ldn, 0);
            vector<float> want_m(Nf, 0.f), want_n(Nf, 0.f);
            uint32_t wid = 0;
            for (int r = 0; r < Nf; r++) {
                int dm = 0, dn = 0;
                for (int b = 0; b < Kf / 32; b++) {
                    uint8_t* bm = hwm.data() + (size_t)r * ldm + (size_t)b * 17;
                    bm[0] = 128;   // E8M0 scale = 1.0
                    const int c = b & 1, g = b >> 1;
                    uint8_t* bn = hwn.data() + (size_t)r * ldn + (size_t)g * 36;
                    bn[2 * c] = bn[2 * c + 1] = 0x40;   // UE4M3 scale = 1.0
                    for (int i = 0; i < 4; i++, wid++) {
                        const uint32_t lo = (wid & 15u) | ((wid >> 4 & 15u) << 8) | ((wid >> 8 & 15u) << 16) |
                                            ((wid >> 12 & 15u) << 24);
                        const uint32_t w = lo | ((wid * 2654435761u ^ 0x9e3779b9u) & 0xf0f0f0f0u);
                        memcpy(bm + 1 + 4 * i, &w, 4);
                        memcpy(bn + 4 + 16 * c + 4 * i, &w, 4);
                        for (int j = 0; j < 4; j++) {
                            const uint8_t by = (uint8_t)(w >> (8 * j));
                            const int vl = fp4_ref[by & 15], vh = fp4_ref[by >> 4];
                            const int idx_m = b * 32 + 4 * i + j;
                            dm += vl * (int)haq[idx_m] + vh * (int)haq[idx_m + 16];
                            const int h = i >> 1, idx_n = g * 64 + c * 32 + h * 16 + (i & 1) * 4 + j;
                            dn += vl * (int)haq[idx_n] + vh * (int)haq[idx_n + 8];
                        }
                    }
                }
                want_m[r] = (float)dm;
                want_n[r] = (float)dn;
            }
            uint8_t *Wm = alloc<uint8_t>(hwm.size()), *Wn = alloc<uint8_t>(hwn.size());
            CK(cudaMemcpy(Wm, hwm.data(), hwm.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(Wn, hwn.data(), hwn.size(), cudaMemcpyHostToDevice));
            float *Cm = alloc<float>(Nf), *Cn = alloc<float>(Nf);
            cu_gemm(mxfp4, Wm, ldm, actf, Cm, 1, Nf, Kf, CU_GEMV);
            cu_gemm(nvfp4, Wn, ldn, actf, Cn, 1, Nf, Kf, CU_GEMV);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            auto gm = read(Cm, Nf), gn = read(Cn, Nf);
            for (int r = 0; r < Nf; r++) {
                CHECK(gm[r] == want_m[r]);
                CHECK(gn[r] == want_n[r]);
            }
            printf("GPU%d fbcu fp4_lut4 exhaustive (MXFP4 + NVFP4, 65536 words vs host E2M1)\n", device);
            for (void* p : allocations)
                CK(cudaFree(p));
            allocations.clear();
        }

        gr_reads(device);
        edits();
        CK(cudaStreamDestroy(st));
    }
}
