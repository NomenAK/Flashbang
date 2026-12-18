// fbcu - CUDA GEMM bench over GGUF-style weights (kernels in fbcu.cu). Weights and the fp64 reference come
// from the scalar fb-op formats; activations are quantized on the GPU and read back for the reference.
#define FB_ISA FB_SCALAR
#define FB_NS fbh
#include "../src/formats/all.h"
#include "fbcu.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>

using namespace fbh;

// a CUDA call that must succeed
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                                                      \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

static void gen_weights(Type t, uint8_t* p, int rows, int K, uint64_t seed) {
    with_type(t, [&]<class T>() {
        if constexpr (requires(uint8_t * r, int k, Rng& g) { T::gen(r, k, g); })
            for (int i = 0; i < rows; i++) {
                Rng r(seed * 1000003 + i);
                T::gen(p + i * row_bytes(t, K), K, r);
            }
    });
}

static void deq_row(Type t, const uint8_t* row, int K, float* out) {
    with_type(t, [&]<class T>() {
        for (int k = 0; k < K; k += 32) {
            if constexpr (T::kInt) {
                int8_t q[32];
                float s[8], m[8];
                T::dec_ref(row, k, q, s, m);
                for (int e = 0; e < 32; e++)
                    out[k + e] = q[e] * s[e / 4] + (T::kMin ? m[e / 4] : 0.0f);
            } else {
                T::decf_ref(row, k, out + k);
            }
        }
    });
}

static int few_pos(int i) {   // fbcu.cu's
    return (i & ~63) + i % 16 / 4 * 16 + i % 64 / 16 * 4 + i % 4;
}

static vector<string> split(const string& s) {
    vector<string> r;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == string::npos)
            b = s.size();
        if (b > a)
            r.push_back(s.substr(a, b - a));
        a = b + 1;
    }

    return r;
}

int main(int argc, char** argv) {
    vector<int> Ms = { 1, 8, 512 };
    int N = 4096, K = 4096, G = 0, dev = 0, path = CU_AUTO;
    double min_time = 0.3;
    vector<string> wsel;
    for (int i = 1; i < argc; i++) {
        string s = argv[i];
        auto next = [&]() { return string(i + 1 < argc ? argv[++i] : ""); };
        if (s == "-m") {
            Ms.clear();
            for (auto& v : split(next()))
                Ms.push_back(atoi(v.c_str()));
        } else if (s == "-n")
            N = atoi(next().c_str());
        else if (s == "-k")
            K = atoi(next().c_str());
        else if (s == "-g")
            G = atoi(next().c_str());
        else if (s == "-w")
            wsel = split(next());
        else if (s == "-d")
            dev = atoi(next().c_str());
        else if (s == "-s")
            min_time = atof(next().c_str());
        else if (s == "-p") {
            string p = next();
            path = p == "mma" ? CU_MMA : p == "gemv" ? CU_GEMV : p == "mma32" ? CU_MMA32 : p == "few" ? CU_FEW : p == "fp4" || p == "fp4x2" ? CU_FP4 : CU_AUTO;
            cu_fp4_parts = path != CU_FP4 ? 0 : p == "fp4" ? 1 : 2;
        } else {
            printf("fbcu: C[MxN] = A[MxK] * W[NxK]^T on the GPU\n"
                   "  -m M,M,..  rows (default 1,8,512)   -n N -k K (default 4096; N %% 128, K %% 256)\n"
                   "  -w types   weight types (default all supported)   -d device   -s sec min timing (0.3)\n"
                   "  -p path    auto (gemv for M <= 8, else mma), mma, mma32, gemv, few (M <= 64),\n"
                   "             fp4, fp4x2 (nvfp4 on sm_120, activations of one or two parts)\n"
                   "  -g groups  a MoE layer: each of G matrices times its own M rows (gemv, mma, fp4)\n");
            return 1;
        }
    }

    for (int i = 0; i < 65536; i++)
        g_f16[i] = f16_soft((uint16_t)i);
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    int clk = 0, mclk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev);
    printf("device %d: %s, sm_%d%d, %d SMs, %.0f MHz, %.0f GB/s peak\n", dev, pr.name, pr.major, pr.minor, pr.multiProcessorCount,
           clk * 1e-3, 2.0 * mclk * 1e3 * (pr.memoryBusWidth / 8) * 1e-9);
    cu_init();

    const int NG = std::max(G, 1), Mmax = *std::max_element(Ms.begin(), Ms.end()) * NG;
    vector<float> A((size_t)Mmax * K);
    Rng r(42);
    for (float& x : A)
        x = r.gauss();
    float *dA, *dC;
    CuAct act;
    CK(cudaMalloc((void**)&dA, A.size() * 4));
    CK(cudaMalloc((void**)&dC, (size_t)Mmax * N * 4));
    CK(cudaMalloc((void**)&act.q, A.size()));
    CK(cudaMalloc((void**)&act.s, A.size() / 32 * 4));
    CK(cudaMalloc((void**)&act.m, A.size() / 16 * 4));
    CK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
    int *dng, *doff, *dslot, *dtiles;   // groups: their number, rows, matrices; tiles
    CK(cudaMalloc((void**)&dng, 4));
    CK(cudaMalloc((void**)&doff, (NG + 1) * 4));
    CK(cudaMalloc((void**)&dslot, NG * 4));
    CK(cudaMalloc((void**)&dtiles, cu_mma_tiles_ints(NG, Mmax) * 4));
    CK(cudaMemcpy(dng, &NG, 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    if (G)
        printf("%d groups of M rows, ", G);
    printf("N=%d K=%d\n%-8s %5s %10s %9s %9s %9s %9s\n", N, K, "weights", "M", "us", "TOPS", "W GB/s", "err", "act err");
    int fails = 0;
    for_each(WeightTypes{}, [&]<class W>() {
        if (!cu_supported(W::id) || (path == CU_FEW && !cu_few(W::id, 32, K)) || (path == CU_FP4 && !cu_fp4(W::id, K)))
            return;

        if (!wsel.empty() && std::find(wsel.begin(), wsel.end(), kTypes[W::id].name) == wsel.end())
            return;

        const size_t ldw = row_bytes(W::id, K);
        vector<uint8_t> Wh(ldw * N);
        gen_weights(W::id, Wh.data(), N, K, 7 + W::id);
        uint8_t* dW;
        CK(cudaMalloc((void**)&dW, Wh.size() * NG + 16));   // cu_gemm may read a few bytes past the last row
        for (int g = 0; g < NG; g++)
            CK(cudaMemcpy(dW + g * Wh.size(), Wh.data(), Wh.size(), cudaMemcpyHostToDevice));

        // sampled reference columns, dequantized once
        const int ns = 16;
        vector<int> cols(ns);
        vector<vector<float>> wf(ns, vector<float>(K));
        for (int i = 0; i < ns; i++) {
            cols[i] = i == ns - 1 ? N - 1 : (int)(r.next() % N);
            deq_row(W::id, Wh.data() + cols[i] * ldw, K, wf[i].data());
        }

        auto mul = [&](int M) {
            const int gm = M / NG;
            if (G && (path == CU_GEMV || (path == CU_AUTO && gm <= 8))) {
                cu_gemv_grouped(W::id, dW, ldw, Wh.size(), dng, dslot, doff, nullptr, G, act, dC, N, K);
            } else if (G) {
                cu_mma_tiles(W::id, K, dng, doff, G, dtiles);
                cu_mma_grouped(W::id, dW, ldw, Wh.size(), dtiles, dslot, doff, nullptr, G, M, act, dC, N, K);
            } else if (path == CU_FEW)
                cu_gemm_few(W::id, CuMats{ { dW }, { dC }, { N } }, ldw, act, M, K);
            else
                cu_gemm(W::id, dW, ldw, act, dC, M, N, K, path);
        };
        for (int Mg : Ms) {
            const int M = Mg * NG;
            vector<int> off(NG + 1), slot(NG);
            for (int g = 0; g < NG; g++) {
                off[g + 1] = off[g] + Mg;
                slot[g] = g;
            }
            CK(cudaMemcpy(doff, off.data(), off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dslot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice));
            cu_quant(W::id, dA, M, K, act, path);
            mul(M);
            CK(cudaDeviceSynchronize());
            vector<int8_t> q((size_t)M * K);
            vector<float> s((size_t)M * K / 32), C((size_t)M * N);
            vector<uint8_t> sc((size_t)M * K / 8);
            CK(cudaMemcpy(sc.data(), act.m, sc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q.data(), act.q, q.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.data(), act.s, s.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
            auto a = [&](size_t m, int k) {   // the activation as quantized
                if (path == CU_FP4) {   // byte j of a 16's 8: elements j and 8 + j
                    double v = 0;
                    for (size_t c = m * cu_fp4_parts; c < (m + 1) * cu_fp4_parts; c++) {
                        const uint8_t b = (uint8_t)q[c * (K / 2) + k / 16 * 8 + k % 8];
                        v += (double)kValuesFP4[k % 16 < 8 ? b & 15 : b >> 4] * ue4m3_half(sc[c * (K / 16) + k / 16]) * s[c];
                    }
                    return v;
                }
                return (double)q[m * K + (path == CU_FEW ? few_pos(k) : k)] * s[(m * K + k) / 32];
            };
            double emax = 0, rmax = 0, ea = 0, sa = 0;
            for (int k = 0; k < K; k++) {
                ea += (A[k] - a(0, k)) * (A[k] - a(0, k));
                sa += (double)A[k] * A[k];
            }
            for (int i = 0; i < ns; i++)
                for (int m : { 0, M / 2, M - 1, (int)(r.next() % M) }) {
                    double ref = 0;
                    for (int k = 0; k < K; k++)
                        ref += wf[i][k] * a(m, k);
                    rmax = std::max(rmax, fabs(ref));
                    emax = std::max(emax, fabs(ref - C[(size_t)m * N + cols[i]]));
                }
            const double err = emax / (rmax > 0 ? rmax : 1);
            int reps = 1;
            double dt;
            for (;;) {
                cudaEventRecord(e0);
                for (int i = 0; i < reps; i++)
                    mul(M);
                cudaEventRecord(e1);
                CK(cudaEventSynchronize(e1));
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                dt = ms * 1e-3 / reps;
                if (ms * 1e-3 >= min_time)
                    break;

                reps = std::max(reps * 2, (int)(min_time / std::max(dt, 1e-7)) + 1);
            }

            const bool ok = err <= 1e-4;
            fails += !ok;
            printf("%-8s %5d %10.1f %9.2f %9.1f %9.1e %9.1e%s\n", kTypes[W::id].name, Mg, dt * 1e6, 2.0 * M * N * K / dt * 1e-12,
                   (double)Wh.size() * NG / dt * 1e-9, err, sqrt(ea / sa), ok ? "" : " FAIL");
            fflush(stdout);
        }

        CK(cudaFree(dW));
    });

    if (fails)
        printf("%d FAILED\n", fails);
    return fails ? 2 : 0;
}
