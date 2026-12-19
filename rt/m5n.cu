// GPU ops of Mistral 5 Nano (rt/m5n_ops.h). Straightforward kernels: correctness first, tuned later.
#include "m5n_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

constexpr int D = 3072, NR = 3;                      // stream width, streams
constexpr int GH = 24, GK = 128, GV = 64, GN = 3;    // GDP heads, k and v head sizes, Householder steps a token
constexpr int AH = 16, AD = 256, IH = 4, ID = 128;   // MQA heads, head size; indexer heads, size
constexpr int ITOP = 2048;                           // positions a query keeps once it sees more
constexpr int NE = 512, MK = 10, DL = 768;           // experts, experts a token, latent width
constexpr size_t PE = M5N_PAGE, OI = (size_t)KP * 2 * AD;   // a layer's page, its index keys (elements)

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float rankable(float x) {
    return fmaxf(x, -FLT_MAX);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// per-32 symmetric int8 quantization across a full warp (bit-identical to fbcu.cu k_quant<32, 0>)
__device__ __forceinline__ void quant32(float x, size_t idx, int8_t* aq, float* as) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(x);
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax / 127.0f;
    const int q = s > 0 ? __float2int_rn(x / s) : 0;
    aq[idx] = (int8_t)q;
    if (!lane)
        as[idx >> 5] = s;
}

// the sum over the block, in every thread
__device__ float block_sum(float v) {
    __shared__ float s[32];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (!l)
        s[w] = v;
    __syncthreads();
    v = threadIdx.x < nw ? s[threadIdx.x] : 0.f;
    if (!w)
        v = warp_sum(v);
    if (!threadIdx.x)
        s[0] = v;
    __syncthreads();
    v = s[0];
    __syncthreads();
    return v;
}

// the exclusive prefix sum over the block's threads, in each thread; the total in *tot
__device__ int block_scan(int v, int* tot) {
    __shared__ int s[33];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (l >= o)
            x += y;
    }

    __syncthreads();
    if (l == 31)
        s[w] = x;
    __syncthreads();
    if (!threadIdx.x) {
        int a = 0;
        for (int i = 0; i < nw; i++) {
            const int b = s[i];
            s[i] = a;
            a += b;
        }

        s[32] = a;
    }

    __syncthreads();
    const int r = s[w] + x - v;
    *tot = s[32];
    __syncthreads();
    return r;
}

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

unsigned segs(int T) {
    return T < MSX ? T : MSX;
}

// FP8 E4M3 without scales (saturates at +-448), matching rt/ops.cu
__device__ __forceinline__ uint8_t f_e4m3(float f) {
    const uint32_t s = __float_as_uint(f) >> 24 & 0x80;
    const float a = fminf(fabsf(f), 448.f);
    if (a < 0.015625f)
        return (uint8_t)(s | __float2int_rn(a * 512.f));   // subnormal (8 rounds up to the first normal)
    uint32_t u = __float_as_uint(a);
    u += 0x7ffff + (u >> 20 & 1);
    return (uint8_t)(s | ((u >> 23) - 120) << 3 | (u >> 20 & 7));
}

__device__ __forceinline__ void stk(void* p, size_t i, int t, float v) {
    if (t == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (t == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else if (t == KV_E4M3)
        ((uint8_t*)p)[i] = f_e4m3(v);
    else
        ((float*)p)[i] = v;
}

// ---- the wide residual

__global__ void k_read(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)(idx ? idx[t] : t) * NR * D;
    const float c0 = sigm(lg[0]), c1 = sigm(lg[1]), c2 = sigm(lg[2]);
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = c0 * r[i] + c1 * r[D + i] + c2 * r[2 * D + i];
        ss += y[k] * y[k];
    }

    float* o = out + (size_t)t * D;
    const float rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        o[i] = y[k] * rs * w[i];
    }
}

template <bool WRITE_OUT>
__global__ void k_read_quant(const float* R, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * NR * D;
    const float c0 = sigm(lg[0]), c1 = sigm(lg[1]), c2 = sigm(lg[2]);
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = c0 * r[i] + c1 * r[D + i] + c2 * r[2 * D + i];
        ss += y[k] * y[k];
    }

    float* o = WRITE_OUT ? out + (size_t)t * D : nullptr;
    const float rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        const float val = y[k] * rs * w[i];
        if (WRITE_OUT)
            o[i] = val;
        quant32(val, (size_t)t * D + i, aq, as);
    }
}

__global__ void k_write(float* R, const float* y, const float* y2, const float* wl, const float* rl) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    const size_t i = (size_t)t * D + d;
    const float u = y2 ? y[i] + y2[i] : y[i];
    float* r = R + (size_t)t * NR * D + d;
#pragma unroll
    for (int s = 0; s < NR; s++)
        r[s * D] = r[s * D] * (1 - 0.1f * sigm(-rl[s])) + 2 * sigm(wl[s]) * u;
}

// ---- gated delta product

// element offset of segment s's recurrent state in buffer (current + ahead) % (its buffers) of its slot (as rt/ops.cu's)
__device__ __forceinline__ size_t sbase(const Meta* m, int s, size_t stride, int ahead) {
    const int slot = m->sslot[s];
    return (sbuf_first(slot, m->n2, m->nc, m->nb) + (m->sbuf[s] + ahead) % sbuf_count(slot, m->n2, m->nc, m->nb)) * stride;
}

// the buffer ahead of the current one that takes the state after token t of segment s (0: not a checkpoint)
__device__ __forceinline__ int ckpt_ahead(const Meta* m, int s, int t) {
    const int k = t - m->s0[s] - m->ckpt[s];
    return m->ckpt[s] >= 0 && k >= 0 && t < m->s0[s] + m->sn[s] - 1 ? k + 1 : 0;
}

template <int ST> __device__ __forceinline__ float sload(const void* S, size_t i) {
    return ST == 0   ? ((const float*)S)[i]
           : ST == 1 ? __half2float(((const __half*)S)[i])
                     : __uint_as_float((uint32_t)((const uint16_t*)S)[i] << 16);
}

template <int ST> __device__ __forceinline__ void sstore(void* S, size_t i, float v) {
    if (ST == 0)
        ((float*)S)[i] = v;
    else if (ST == 1)
        ((__half*)S)[i] = __float2half(v);
    else
        ((__nv_bfloat16*)S)[i] = __float2bfloat16(v);
}

// a block per (head, 32 of its 64 state columns); 8 groups of 32 threads split the 128 k rows (16 each) and hold their
// 16 x 32 part of the state in registers for the whole segment (as k_kda's). A token: three delta steps and the output,
// each a sum over the groups in its own part of red (one barrier each); its q and k in one half of qk, the next token's
// written to the other meanwhile
constexpr int GJ = 32, GG = 8, GI = GK / GG, QK = GK + GN * GK;

template <int ST>
__global__ void __launch_bounds__(GJ* GG) k_gdp(const float* q, const float* k, const float* v, const float* a, const float* b,
                                                const float* A_log, const float* dtb, void* S, size_t sstride, float* y, const Meta* m) {
    const int h = blockIdx.x / (GV / GJ), sg = blockIdx.y;
    if (sg >= m->nseg)
        return;

    const int jj = threadIdx.x % GJ, g = threadIdx.x / GJ, j = blockIdx.x % (GV / GJ) * GJ + jj, i0 = g * GI;
    __shared__ float qk[2][QK], red[GN + 1][GG][GJ];
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GK * GV;
    float s[GI];
#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        s[ii] = sload<ST>(S, sh + (size_t)(i0 + ii) * GV + j);

    // the next token's: 2 of the head's 512 q and k values, the column's v and the beta logits, the decay logit
    float nqk[2], nv[GN], nb[GN], na;
    auto next = [&](int t) {
#pragma unroll
        for (int x = 0; x < 2; x++) {
            const int e = threadIdx.x + x * GJ * GG;
            nqk[x] = e < GK ? q[((size_t)t * GH + h) * GK + e] : k[((size_t)t * GH + h) * GN * GK + e - GK];
        }
#pragma unroll
        for (int x = 0; x < GN; x++) {
            nv[x] = v[(((size_t)t * GH + h) * GN + x) * GV + j];
            nb[x] = b[((size_t)t * GH + h) * GN + x];
        }
        na = a[(size_t)t * GH + h];
    };

    const int ts = m->s0[sg], te = ts + m->sn[sg];
    const float scale = rsqrtf((float)GK), ea = expf(A_log[h]), db = dtb[h];
    next(ts);
    qk[0][threadIdx.x] = nqk[0];
    qk[0][threadIdx.x + GJ * GG] = nqk[1];
    __syncthreads();
    for (int t = ts; t < te; t++) {
        const float* qs = qk[(t - ts) & 1];
        const float xa = na + db, decay = expf(-ea * (xa > 20.f ? xa : log1pf(expf(xa))));
        float vv[GN], beta[GN];
#pragma unroll
        for (int x = 0; x < GN; x++) {
            vv[x] = nv[x];
            beta[x] = sigm(nb[x]);
        }
        if (t + 1 < te)
            next(t + 1);

        // the steps, the decay before the first: e = beta (v - S^T k), S += k e^T, S^T k summed over the groups
#pragma unroll
        for (int x = 0; x < GN; x++) {
            const float* ks = qs + GK + x * GK;
            float mem = 0;
#pragma unroll
            for (int ii = 0; ii < GI; ii++) {
                if (!x)
                    s[ii] *= decay;
                mem += s[ii] * ks[i0 + ii];
            }
            red[x][g][jj] = mem;
            __syncthreads();
            mem = 0;
#pragma unroll
            for (int kk = 0; kk < GG; kk++)
                mem += red[x][kk][jj];
            const float e = (vv[x] - mem) * beta[x];
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                s[ii] += ks[i0 + ii] * e;
        }

        // the output for q, summed over the groups
        float o = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++)
            o += s[ii] * qs[i0 + ii];
        red[GN][g][jj] = o;
        if (t + 1 < te) {
            float* nx = qk[(t - ts + 1) & 1];   // last read by the token before
            nx[threadIdx.x] = nqk[0];
            nx[threadIdx.x + GJ * GG] = nqk[1];
        }
        __syncthreads();
        if (!g) {
            float acc = 0;
#pragma unroll
            for (int kk = 0; kk < GG; kk++)
                acc += red[GN][kk][jj];
            y[((size_t)t * GH + h) * GV + j] = acc * scale;
        }

        if (const int c = ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * GK * GV;
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                sstore<ST>(S, sk + (size_t)(i0 + ii) * GV + j, s[ii]);
        }
    }

#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        sstore<ST>(S, sh + (size_t)(i0 + ii) * GV + j, s[ii]);
}

// chunk-parallel WY prefill GDP on TF32 tensor cores (16 tokens x 3 Householder steps = 48 sub-steps a chunk;
// E = T^-1 (U - W S), T^-1 via 3x3 block inversion, state S kept in MMA registers; short/checkpointed tails fall through)

__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

constexpr int WY_BT = 16, WY_L = GN * WY_BT, GV_BLK = 32;

// padded shared strides (multiples of 4 floats) avoid bank conflicts on m16n8k8 MMA loads
struct WyMem {
    static constexpr int KS = GK + 4, VS = GV_BLK + 8, TS = WY_L + 4, WS = 24;
    uint32_t K[WY_L][KS];        // 48 x 132 TF32
    uint32_t Q[WY_BT][KS];       // 16 x 132 TF32
    float V[WY_L][VS];           // V -> Z -> E
    float G[WY_BT];              // cumulative log-decay
    float expG[WY_BT];           // exp(G)
    float D[WY_BT][WY_BT + 1];   // exp(G[r] - G[c]) for r >= c
    float B[WY_L];               // beta per sub-step
    union {
        float S[GK][VS];         // state snapshot (TF32 bits in WY loop, f32 in scalar tail)
        struct {
            float T[WY_L][TS];   // M -> T -> A = T^-1
            float P[WY_BT][TS];  // tril(Qtilde K^T)
            float W[WY_L][WS];   // block-inversion staging (T + P + W <= S)
        } p2;
    } u;
};

template <int ST>
__global__ void __launch_bounds__(256)
k_gdp_wy(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ a,
         const float* __restrict__ b, const float* __restrict__ A_log, const float* __restrict__ dtb, void* S, size_t sstride,
         float* __restrict__ y, const Meta* m) {
    constexpr int NJ = GV_BLK / 16;

    const int sg = blockIdx.y;
    if (sg >= m->nseg)
        return;
    const int ts = m->s0[sg], te = ts + m->sn[sg];
    if (ts >= te)
        return;

    const int h = blockIdx.x >> 1, vh = blockIdx.x & 1, j0 = vh * GV_BLK;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 1, wn = wid & 1, g = lane >> 2, t = lane & 3;
    const int v_base = wn * 16;

    extern __shared__ __align__(16) char smem[];
    WyMem& M = *(WyMem*)smem;

    // Persistent state S (128 x 32) in mma accumulator layout: 4x2 warps -> 32 x 16 per warp
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GK * GV + j0;
    float Sreg[2][NJ][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = wm * 32 + mi * 16 + g;
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
            const int c0 = v_base + nj * 8 + 2 * t;
            Sreg[mi][nj][0] = sload<ST>(S, sh + (size_t)r0 * GV + c0);
            Sreg[mi][nj][1] = sload<ST>(S, sh + (size_t)r0 * GV + c0 + 1);
            Sreg[mi][nj][2] = sload<ST>(S, sh + (size_t)(r0 + 8) * GV + c0);
            Sreg[mi][nj][3] = sload<ST>(S, sh + (size_t)(r0 + 8) * GV + c0 + 1);
        }
    }

    // Precompute constant load indices once (zero div/mod by GN=3 inside the chunk loop)
    int k_sub[6], k_tok[6], k_gn[6], k_d4[6];
#pragma unroll
    for (int u = 0; u < 6; u++) {
        const int idx = tid + u * 256;
        k_sub[u] = idx >> 5;
        k_d4[u] = idx & 31;
        k_tok[u] = k_sub[u] / GN;
        k_gn[u] = k_sub[u] % GN;
    }
    const int q_tau0 = tid >> 5, q_d4 = tid & 31, q_tau1 = q_tau0 + 8;
    const int v_sub0 = tid >> 3, v_c4 = tid & 7, v_tok0 = v_sub0 / GN, v_gn0 = v_sub0 % GN;
    const int v_sub1 = v_sub0 + 32, v_tok1 = v_sub1 / GN, v_gn1 = v_sub1 % GN;
    const int b_tok = tid / GN, b_gn = tid % GN;
    const int r0_1 = wm < 3 ? wm * 16 + g : g, r1_1 = r0_1 + 8;
    const int r0_1_tok = wm < 3 ? r0_1 / GN : r0_1, r1_1_tok = wm < 3 ? r1_1 / GN : r1_1;

    const float scale = rsqrtf((float)GK), ea = expf(A_log[h]), db = dtb[h];
    int tc = ts;
    for (; tc + WY_BT <= te && m->ckpt[sg] < 0; tc += WY_BT) {
        // load chunk inputs and publish S snapshot
        float4 lk[6], lq0, lq1, lv0, lv1;
#pragma unroll
        for (int u = 0; u < 6; u++)
            lk[u] = ((const float4*)(k + (((size_t)(tc + k_tok[u]) * GH + h) * GN + k_gn[u]) * GK))[k_d4[u]];
        lq0 = ((const float4*)(q + ((size_t)(tc + q_tau0) * GH + h) * GK))[q_d4];
        lq1 = ((const float4*)(q + ((size_t)(tc + q_tau1) * GH + h) * GK))[q_d4];
        lv0 = ((const float4*)(v + (((size_t)(tc + v_tok0) * GH + h) * GN + v_gn0) * GV + j0))[v_c4];
        if (v_sub1 < WY_L)
            lv1 = ((const float4*)(v + (((size_t)(tc + v_tok1) * GH + h) * GN + v_gn1) * GV + j0))[v_c4];

        if (tid < WY_L)
            M.B[tid] = sigm(b[(((size_t)(tc + b_tok) * GH + h) * GN) + b_gn]);
        if (!wid) {
            float gt = 0.f;
            if (lane < WY_BT) {
                const float xa = a[(size_t)(tc + lane) * GH + h] + db;
                gt = -ea * (xa > 20.f ? xa : log1pf(expf(xa)));
            }
#pragma unroll
            for (int o = 1; o < WY_BT; o <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gt, o);
                if (lane >= o && lane < WY_BT)
                    gt += prev;
            }
            if (lane < WY_BT) {
                M.G[lane] = gt;
                M.expG[lane] = expf(gt);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            const int r0 = wm * 32 + mi * 16 + g;
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int cc = v_base + nj * 8 + 2 * t;
                uint32_t* srow0 = (uint32_t*)M.u.S[r0];
                uint32_t* srow1 = (uint32_t*)M.u.S[r0 + 8];
                srow0[cc] = f2tf32(Sreg[mi][nj][0]);
                srow0[cc + 1] = f2tf32(Sreg[mi][nj][1]);
                srow1[cc] = f2tf32(Sreg[mi][nj][2]);
                srow1[cc + 1] = f2tf32(Sreg[mi][nj][3]);
            }
        }
        auto pack4_tf32 = [](float4 x) -> uint4 { return make_uint4(f2tf32(x.x), f2tf32(x.y), f2tf32(x.z), f2tf32(x.w)); };
#pragma unroll
        for (int u = 0; u < 6; u++)
            ((uint4*)M.K[k_sub[u]])[k_d4[u]] = pack4_tf32(lk[u]);
        ((uint4*)M.Q[q_tau0])[q_d4] = pack4_tf32(lq0);
        ((uint4*)M.Q[q_tau1])[q_d4] = pack4_tf32(lq1);
        ((float4*)M.V[v_sub0])[v_c4] = lv0;
        if (v_sub1 < WY_L)
            ((float4*)M.V[v_sub1])[v_c4] = lv1;
        __syncthreads();

        // decay table D[r][c] = exp(G[r] - G[c]) (1 expf/thread, published by the next barrier)
        {
            const int dr = tid >> 4, dc = tid & 15;
            M.D[dr][dc] = dr >= dc ? expf(M.G[dr] - M.G[dc]) : 0.f;
        }

        // [W_rhs (48) ; Qtilde (16)] x S_init -> Z in M.V, Y0 in y0
        float acc1[NJ][4] = {};
        const float sc0_1 = wm < 3 ? M.B[r0_1] * M.expG[r0_1_tok] : M.expG[r0_1_tok];
        const float sc1_1 = wm < 3 ? M.B[r1_1] * M.expG[r1_1_tok] : M.expG[r1_1_tok];
        const uint32_t* rowA0 = wm < 3 ? M.K[r0_1] : M.Q[r0_1];
        const uint32_t* rowA1 = wm < 3 ? M.K[r1_1] : M.Q[r1_1];
        for (int k0 = 0; k0 < GK; k0 += 8) {
            const uint32_t af[4] = { rowA0[k0 + t], rowA1[k0 + t], rowA0[k0 + t + 4], rowA1[k0 + t + 4] };
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int col = v_base + nj * 8 + g;
                const uint32_t b0 = ((const uint32_t*)M.u.S[k0 + t])[col];
                const uint32_t b1 = ((const uint32_t*)M.u.S[k0 + t + 4])[col];
                mma_tf32(acc1[nj], af, b0, b1);
            }
        }
        __syncthreads();   // u.S dead, M.D ready

        float y0[NJ][4];
        if (wm < 3) {
            const float b0 = M.B[r0_1], b1 = M.B[r1_1];
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int c0 = v_base + nj * 8 + 2 * t;
                M.V[r0_1][c0] = b0 * M.V[r0_1][c0] - sc0_1 * acc1[nj][0];
                M.V[r0_1][c0 + 1] = b0 * M.V[r0_1][c0 + 1] - sc0_1 * acc1[nj][1];
                M.V[r1_1][c0] = b1 * M.V[r1_1][c0] - sc1_1 * acc1[nj][2];
                M.V[r1_1][c0 + 1] = b1 * M.V[r1_1][c0 + 1] - sc1_1 * acc1[nj][3];
            }
        } else {
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                y0[nj][0] = sc0_1 * acc1[nj][0];
                y0[nj][1] = sc0_1 * acc1[nj][1];
                y0[nj][2] = sc1_1 * acc1[nj][2];
                y0[nj][3] = sc1_1 * acc1[nj][3];
            }
        }

        // warps 0..5: T = I + M (48x48); warps 6..7: P = tril(Qtilde K^T) (16x48)
        if (wid < 6) {
            const int bi = wid == 0 ? 0 : wid <= 2 ? 1 : 2;
            const int bj = wid == 0 || wid == 1 || wid == 3 ? 0 : wid == 2 || wid == 4 ? 1 : 2;
            const int r0 = bi * 16 + g, r1 = r0 + 8, cbase = bj * 16;
            float accT[2][4] = {};
            for (int k0 = 0; k0 < GK; k0 += 8) {
                const uint32_t af[4] = { M.K[r0][k0 + t], M.K[r1][k0 + t], M.K[r0][k0 + t + 4], M.K[r1][k0 + t + 4] };
#pragma unroll
                for (int nj = 0; nj < 2; nj++) {
                    const int col = cbase + nj * 8 + g;
                    mma_tf32(accT[nj], af, M.K[col][k0 + t], M.K[col][k0 + t + 4]);
                }
            }
            const float b0 = M.B[r0], b1 = M.B[r1];
            const int rt0 = r0 / GN, rt1 = r1 / GN;
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                const int c0 = cbase + nj * 8 + 2 * t, c1 = c0 + 1;
                const int ct0 = c0 / GN, ct1 = c1 / GN;
                M.u.p2.T[r0][c0] = r0 > c0 ? b0 * M.D[rt0][ct0] * accT[nj][0] : r0 == c0 ? 1.f : 0.f;
                M.u.p2.T[r0][c1] = r0 > c1 ? b0 * M.D[rt0][ct1] * accT[nj][1] : r0 == c1 ? 1.f : 0.f;
                M.u.p2.T[r1][c0] = r1 > c0 ? b1 * M.D[rt1][ct0] * accT[nj][2] : r1 == c0 ? 1.f : 0.f;
                M.u.p2.T[r1][c1] = r1 > c1 ? b1 * M.D[rt1][ct1] * accT[nj][3] : r1 == c1 ? 1.f : 0.f;
            }
        } else {
            const int r0 = g, r1 = g + 8, cbase = (wid - 6) * 24;
            float accP[3][4] = {};
            for (int k0 = 0; k0 < GK; k0 += 8) {
                const uint32_t af[4] = { M.Q[r0][k0 + t], M.Q[r1][k0 + t], M.Q[r0][k0 + t + 4], M.Q[r1][k0 + t + 4] };
#pragma unroll
                for (int nj = 0; nj < 3; nj++) {
                    const int col = cbase + nj * 8 + g;
                    mma_tf32(accP[nj], af, M.K[col][k0 + t], M.K[col][k0 + t + 4]);
                }
            }
#pragma unroll
            for (int nj = 0; nj < 3; nj++) {
                const int c0 = cbase + nj * 8 + 2 * t, c1 = c0 + 1;
                const int ct0 = c0 / GN, ct1 = c1 / GN;
                M.u.p2.P[r0][c0] = c0 <= r0 * GN + 2 ? M.D[r0][ct0] * accP[nj][0] : 0.f;
                M.u.p2.P[r0][c1] = c1 <= r0 * GN + 2 ? M.D[r0][ct1] * accP[nj][1] : 0.f;
                M.u.p2.P[r1][c0] = c0 <= r1 * GN + 2 ? M.D[r1][ct0] * accP[nj][2] : 0.f;
                M.u.p2.P[r1][c1] = c1 <= r1 * GN + 2 ? M.D[r1][ct1] * accP[nj][3] : 0.f;
            }
        }
        __syncthreads();

        // A = T^-1: 16x16 diagonal blocks in FP32 registers (warps 0..2), then 3x3 block off-diagonals via TF32 MMA
        if (wid < 3 && lane < 16) {
            const int off = wid * 16, c = lane;
            float ac[16];
            ac[0] = (c == 0) ? 1.f : 0.f;
#pragma unroll
            for (int r = 1; r < 16; r++) {
                const float tr = M.u.p2.T[off + r][off + c];
                float sum = -tr;
                for (int kk = 1; kk < r; kk++) {
                    const float trk = __shfl_sync(0x0000ffffu, tr, kk);
                    if (c < kk)
                        sum -= trk * ac[kk];
                }
                ac[r] = (c < r) ? sum : (c == r ? 1.f : 0.f);
            }
#pragma unroll
            for (int r = 1; r < 16; r++)
                if (c < r)
                    M.u.p2.T[off + r][off + c] = ac[r];
        }
        __syncthreads();

        auto mma16_TT = [&](int rA, int cA, int rB, int cB, float (*out)[4]) {
            out[0][0] = out[0][1] = out[0][2] = out[0][3] = 0.f;
            out[1][0] = out[1][1] = out[1][2] = out[1][3] = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const uint32_t af[4] = { f2tf32(M.u.p2.T[rA + g][cA + k0 + t]), f2tf32(M.u.p2.T[rA + g + 8][cA + k0 + t]),
                                         f2tf32(M.u.p2.T[rA + g][cA + k0 + t + 4]), f2tf32(M.u.p2.T[rA + g + 8][cA + k0 + t + 4]) };
                mma_tf32(out[0], af, f2tf32(M.u.p2.T[rB + k0 + t][cB + g]), f2tf32(M.u.p2.T[rB + k0 + t + 4][cB + g]));
                mma_tf32(out[1], af, f2tf32(M.u.p2.T[rB + k0 + t][cB + 8 + g]), f2tf32(M.u.p2.T[rB + k0 + t + 4][cB + 8 + g]));
            }
        };
        auto mma16_TW = [&](int rA, int cA, int rW, float (*out)[4]) {
            out[0][0] = out[0][1] = out[0][2] = out[0][3] = 0.f;
            out[1][0] = out[1][1] = out[1][2] = out[1][3] = 0.f;
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const uint32_t af[4] = { f2tf32(M.u.p2.T[rA + g][cA + k0 + t]), f2tf32(M.u.p2.T[rA + g + 8][cA + k0 + t]),
                                         f2tf32(M.u.p2.T[rA + g][cA + k0 + t + 4]), f2tf32(M.u.p2.T[rA + g + 8][cA + k0 + t + 4]) };
                mma_tf32(out[0], af, f2tf32(M.u.p2.W[rW + k0 + t][g]), f2tf32(M.u.p2.W[rW + k0 + t + 4][g]));
                mma_tf32(out[1], af, f2tf32(M.u.p2.W[rW + k0 + t][8 + g]), f2tf32(M.u.p2.W[rW + k0 + t + 4][8 + g]));
            }
        };
        auto store16_T = [&](int rD, int cD, float (*val)[4], float sgn) {
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                const int cc = cD + nj * 8 + 2 * t;
                M.u.p2.T[rD + g][cc] = sgn * val[nj][0];
                M.u.p2.T[rD + g][cc + 1] = sgn * val[nj][1];
                M.u.p2.T[rD + g + 8][cc] = sgn * val[nj][2];
                M.u.p2.T[rD + g + 8][cc + 1] = sgn * val[nj][3];
            }
        };
        auto store16_W = [&](int rW, float (*val)[4]) {
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                const int cc = nj * 8 + 2 * t;
                M.u.p2.W[rW + g][cc] = val[nj][0];
                M.u.p2.W[rW + g][cc + 1] = val[nj][1];
                M.u.p2.W[rW + g + 8][cc] = val[nj][2];
                M.u.p2.W[rW + g + 8][cc + 1] = val[nj][3];
            }
        };

        // W[0..15] = T10*A00, W[16..31] = T20*A00, W[32..47] = T21*A11
        float m3[2][4];
        if (wid == 0) {
            mma16_TT(16, 0, 0, 0, m3);
            store16_W(0, m3);
        } else if (wid == 1) {
            mma16_TT(32, 0, 0, 0, m3);
            store16_W(16, m3);
        } else if (wid == 2) {
            mma16_TT(32, 16, 16, 16, m3);
            store16_W(32, m3);
        }
        __syncthreads();

        // A10 = -A11 * W[0..15] into T; A21 = -A22 * W[32..47] kept in m3
        if (wid == 0) {
            mma16_TW(16, 16, 0, m3);
            store16_T(16, 0, m3, -1.f);
        } else if (wid == 1) {
            mma16_TW(32, 32, 32, m3);
        }
        __syncthreads();

        // W[32..47] = W[16..31] + T21 * A10 (T21 still intact)
        if (wid == 0) {
            float m3_20[2][4];
            mma16_TT(32, 16, 16, 0, m3_20);
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                const int cc = nj * 8 + 2 * t;
                m3_20[nj][0] += M.u.p2.W[16 + g][cc];
                m3_20[nj][1] += M.u.p2.W[16 + g][cc + 1];
                m3_20[nj][2] += M.u.p2.W[16 + g + 8][cc];
                m3_20[nj][3] += M.u.p2.W[16 + g + 8][cc + 1];
            }
            store16_W(32, m3_20);
        }
        __syncthreads();

        // A20 = -A22 * W[32..47] and A21 into T[32..47]
        if (wid == 0) {
            mma16_TW(32, 32, 32, m3);
            store16_T(32, 0, m3, -1.f);
        } else if (wid == 1) {
            store16_T(32, 16, m3, -1.f);
        }
        __syncthreads();

        // E = A * Z (48x48 lower-triangular x 48x32 -> M.V)
        float eacc[NJ][4] = {};
        if (wm < 3) {
            const int r0 = wm * 16 + g, r1 = r0 + 8, klim = (wm + 1) * 16;
            for (int k0 = 0; k0 < klim; k0 += 8) {
                const uint32_t af[4] = { f2tf32(M.u.p2.T[r0][k0 + t]), f2tf32(M.u.p2.T[r1][k0 + t]), f2tf32(M.u.p2.T[r0][k0 + t + 4]),
                                         f2tf32(M.u.p2.T[r1][k0 + t + 4]) };
#pragma unroll
                for (int nj = 0; nj < NJ; nj++) {
                    const int col = v_base + nj * 8 + g;
                    mma_tf32(eacc[nj], af, f2tf32(M.V[k0 + t][col]), f2tf32(M.V[k0 + t + 4][col]));
                }
            }
        }
        __syncthreads();   // done reading Z from M.V
        if (wm < 3) {
            const int r0 = wm * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int c0 = v_base + nj * 8 + 2 * t;
                M.V[r0][c0] = eacc[nj][0];
                M.V[r0][c0 + 1] = eacc[nj][1];
                M.V[r1][c0] = eacc[nj][2];
                M.V[r1][c0 + 1] = eacc[nj][3];
            }
        }
        __syncthreads();   // M.V now holds E

        // output Y = (Y0 + P * E) / sqrt(128) (warps wm == 3)
        if (wm == 3) {
            const int r0 = g, r1 = g + 8;
            for (int k0 = 0; k0 < WY_L; k0 += 8) {
                const uint32_t af[4] = { f2tf32(M.u.p2.P[r0][k0 + t]), f2tf32(M.u.p2.P[r1][k0 + t]), f2tf32(M.u.p2.P[r0][k0 + t + 4]),
                                         f2tf32(M.u.p2.P[r1][k0 + t + 4]) };
#pragma unroll
                for (int nj = 0; nj < NJ; nj++) {
                    const int col = v_base + nj * 8 + g;
                    mma_tf32(y0[nj], af, f2tf32(M.V[k0 + t][col]), f2tf32(M.V[k0 + t + 4][col]));
                }
            }
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int c0 = j0 + v_base + nj * 8 + 2 * t;
                const size_t y0i = ((size_t)(tc + r0) * GH + h) * GV + c0;
                const size_t y1i = ((size_t)(tc + r1) * GH + h) * GV + c0;
                y[y0i] = y0[nj][0] * scale;
                y[y0i + 1] = y0[nj][1] * scale;
                y[y1i] = y0[nj][2] * scale;
                y[y1i + 1] = y0[nj][3] * scale;
            }
        }

        // state update Sreg = exp(G_last) * Sreg + Ktilde^T * E
        const float cdec = M.expG[WY_BT - 1];
#pragma unroll
        for (int mi = 0; mi < 2; mi++)
#pragma unroll
            for (int nj = 0; nj < NJ; nj++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    Sreg[mi][nj][e] *= cdec;

        for (int k0 = 0; k0 < WY_L; k0 += 8) {
            const int sub0 = k0 + t, sub1 = k0 + t + 4;
            const float dk0 = M.D[WY_BT - 1][sub0 / GN], dk1 = M.D[WY_BT - 1][sub1 / GN];
            uint32_t bv0[NJ], bv1[NJ];
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int col = v_base + nj * 8 + g;
                bv0[nj] = f2tf32(dk0 * M.V[sub0][col]);
                bv1[nj] = f2tf32(dk1 * M.V[sub1][col]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int kr0 = wm * 32 + mi * 16 + g, kr1 = kr0 + 8;
                const uint32_t af[4] = { M.K[sub0][kr0], M.K[sub0][kr1], M.K[sub1][kr0], M.K[sub1][kr1] };
#pragma unroll
                for (int nj = 0; nj < NJ; nj++)
                    mma_tf32(Sreg[mi][nj], af, bv0[nj], bv1[nj]);
            }
        }
        __syncthreads();
    }

    // ---- Tail (< WY_BT tokens) or segment with checkpoints: inline scalar recurrence on the same state
    if (tc < te) {
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            const int r0 = wm * 32 + mi * 16 + g;
#pragma unroll
            for (int nj = 0; nj < NJ; nj++) {
                const int c0 = v_base + nj * 8 + 2 * t;
                M.u.S[r0][c0] = Sreg[mi][nj][0];
                M.u.S[r0][c0 + 1] = Sreg[mi][nj][1];
                M.u.S[r0 + 8][c0] = Sreg[mi][nj][2];
                M.u.S[r0 + 8][c0 + 1] = Sreg[mi][nj][3];
            }
        }
        __syncthreads();

        constexpr int GG_S = 256 / GV_BLK, GI_S = GK / GG_S;
        const int jj = tid % GV_BLK, gs = tid / GV_BLK, is0 = gs * GI_S;
        float sc[GI_S];
#pragma unroll
        for (int ii = 0; ii < GI_S; ii++)
            sc[ii] = M.u.S[is0 + ii][jj];
        __syncthreads();

        float* qk_sc = (float*)&M.K[0][0];
        float* red_sc = &M.V[0][0];
        for (int ti = tc; ti < te; ti++) {
            qk_sc[tid] = tid < GK ? q[((size_t)ti * GH + h) * GK + tid] : k[((size_t)ti * GH + h) * GN * GK + tid - GK];
            qk_sc[tid + 256] = k[((size_t)ti * GH + h) * GN * GK + tid + 256 - GK];
            __syncthreads();

            const float xa = a[(size_t)ti * GH + h] + db, decay = expf(-ea * (xa > 20.f ? xa : log1pf(expf(xa))));
#pragma unroll
            for (int x = 0; x < GN; x++) {
                const float* ks = qk_sc + GK + x * GK;
                const float beta = sigm(b[((size_t)ti * GH + h) * GN + x]);
                const float vv = v[(((size_t)ti * GH + h) * GN + x) * GV + j0 + jj];
                float mem = 0.f;
#pragma unroll
                for (int ii = 0; ii < GI_S; ii++) {
                    if (!x)
                        sc[ii] *= decay;
                    mem += sc[ii] * ks[is0 + ii];
                }
                red_sc[gs * GV_BLK + jj] = mem;
                __syncthreads();
                mem = 0.f;
#pragma unroll
                for (int kk = 0; kk < GG_S; kk++)
                    mem += red_sc[kk * GV_BLK + jj];
                const float err = (vv - mem) * beta;
#pragma unroll
                for (int ii = 0; ii < GI_S; ii++)
                    sc[ii] += ks[is0 + ii] * err;
                __syncthreads();
            }

            float o = 0.f;
#pragma unroll
            for (int ii = 0; ii < GI_S; ii++)
                o += sc[ii] * qk_sc[is0 + ii];
            red_sc[gs * GV_BLK + jj] = o;
            __syncthreads();
            if (!gs) {
                float acc = 0.f;
#pragma unroll
                for (int kk = 0; kk < GG_S; kk++)
                    acc += red_sc[kk * GV_BLK + jj];
                y[((size_t)ti * GH + h) * GV + j0 + jj] = acc * scale;
            }
            if (const int c = ckpt_ahead(m, sg, ti)) {
                const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * GK * GV + j0;
#pragma unroll
                for (int ii = 0; ii < GI_S; ii++)
                    sstore<ST>(S, sk + (size_t)(is0 + ii) * GV + jj, sc[ii]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int ii = 0; ii < GI_S; ii++)
            sstore<ST>(S, sh + (size_t)(is0 + ii) * GV + jj, sc[ii]);
        return;
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = wm * 32 + mi * 16 + g;
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
            const int c0 = v_base + nj * 8 + 2 * t;
            sstore<ST>(S, sh + (size_t)r0 * GV + c0, Sreg[mi][nj][0]);
            sstore<ST>(S, sh + (size_t)r0 * GV + c0 + 1, Sreg[mi][nj][1]);
            sstore<ST>(S, sh + (size_t)(r0 + 8) * GV + c0, Sreg[mi][nj][2]);
            sstore<ST>(S, sh + (size_t)(r0 + 8) * GV + c0 + 1, Sreg[mi][nj][3]);
        }
    }
}

// a warp per (token, head)
__global__ void k_gate_norm(const float* o, const float* z, const float* w, float eps, float* y, int n) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n)
        return;

    const size_t i = (size_t)r * GV + lane;
    const float z0 = z[i], z1 = z[i + 32], x0 = o[i] * z0 * sigm(z0), x1 = o[i + 32] * z1 * sigm(z1);
    const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / GV + eps);
    const int c = r % GH * GV + lane;
    y[i] = x0 * rs * w[c];
    y[i + 32] = x1 * rs * w[c + 32];
}

__global__ void k_gate_norm_quant(const float* o, const float* z, const float* w, float eps, int8_t* aq, float* as, int n) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n)
        return;

    const size_t i = (size_t)r * GV + lane;
    const float z0 = z[i], z1 = z[i + 32], x0 = o[i] * z0 * sigm(z0), x1 = o[i + 32] * z1 * sigm(z1);
    const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / GV + eps);
    const int c = r % GH * GV + lane;
    quant32(x0 * rs * w[c], i, aq, as);
    quant32(x1 * rs * w[c + 32], i + 32, aq, as);
}

// decode GDP (T <= 16): one block per (head, segment) fusing conv4+SiLU, L2 norm, 3-step delta rule, gate norm and optional quant
constexpr int FG = 4, FI = GK / FG;
constexpr int FGQ = GH * GK, FGKW = GH * GN * GK, FGVW = GH * GN * GV;

template <int ST, bool QUANT>
__global__ void __launch_bounds__(256)
k_gdp_fused(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ a,
            const float* __restrict__ b, const float* __restrict__ z, const float* __restrict__ cq, const float* __restrict__ ck,
            const float* __restrict__ cv, const float* __restrict__ A_log, const float* __restrict__ dtb, const float* __restrict__ onorm,
            float eps, float* tail, size_t cstride, void* S, size_t sstride, float* y, int8_t* aq, float* as, const Meta* m) {
    const int h = blockIdx.x, sg = blockIdx.y;
    if (sg >= m->nseg)
        return;

    const int ts = m->s0[sg], te = ts + m->sn[sg];
    if (ts >= te)
        return;

    const int tid = threadIdx.x, g = tid >> 6, j = tid & 63, i0 = g * FI;
    const int lane = tid & 31, wid = tid >> 5, half = tid >> 7, e = tid & 127;
    __shared__ float qk[GK + GN * GK], vs[GN][GV], red[GN + 1][FG][GV], l2s[16], gn_s[2];

    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * GK * GV;
    float s[FI];
#pragma unroll
    for (int ii = 0; ii < FI; ii++)
        s[ii] = sload<ST>(S, sh + (size_t)(i0 + ii) * GV + j);

    float* ct0 = tail + sbase(m, sg, cstride, 0);
    const int cA = half ? (h * GN) * GK + e : h * GK + e;
    const int stA = half ? FGKW : FGQ;
    const size_t oA = half ? 3 * FGQ : 0;
    float tA0 = ct0[oA + cA], tA1 = ct0[oA + stA + cA], tA2 = ct0[oA + 2 * stA + cA];
    const float4 wA = ((const float4*)(half ? ck : cq))[cA];

    const int cB = (h * GN + (half ? 2 : 1)) * GK + e;
    float tB0 = ct0[3 * FGQ + cB], tB1 = ct0[3 * FGQ + FGKW + cB], tB2 = ct0[3 * FGQ + 2 * FGKW + cB];
    const float4 wB = ((const float4*)ck)[cB];

    const int cV = (h * GN + g) * GV + j;
    const size_t oV = 3 * (FGQ + FGKW);
    float tV0 = 0.f, tV1 = 0.f, tV2 = 0.f;
    float4 wV = make_float4(0.f, 0.f, 0.f, 0.f);
    if (g < GN) {
        tV0 = ct0[oV + cV];
        tV1 = ct0[oV + FGVW + cV];
        tV2 = ct0[oV + 2 * FGVW + cV];
        wV = ((const float4*)cv)[cV];
    }

    const float scale = rsqrtf((float)GK), ea = expf(A_log[h]), db = dtb[h];
    for (int t = ts; t < te; t++) {
        // conv4 + SiLU for q, k[0..2], v[0..2]
        const float inA = (half ? k : q)[(size_t)t * stA + cA];
        const float oA_val = wA.x * tA0 + wA.y * tA1 + wA.z * tA2 + wA.w * inA;
        tA0 = tA1;
        tA1 = tA2;
        tA2 = inA;
        const float sA = oA_val * sigm(oA_val);

        const float inB = k[(size_t)t * FGKW + cB];
        const float oB_val = wB.x * tB0 + wB.y * tB1 + wB.z * tB2 + wB.w * inB;
        tB0 = tB1;
        tB1 = tB2;
        tB2 = inB;
        const float sB = oB_val * sigm(oB_val);

        const float wsA = warp_sum(sA * sA), wsB = warp_sum(sB * sB);
        if (!lane) {
            l2s[wid] = wsA;
            l2s[8 + wid] = wsB;
        }
        if (g < GN) {
            const float inV = v[(size_t)t * FGVW + cV];
            const float oV_val = wV.x * tV0 + wV.y * tV1 + wV.z * tV2 + wV.w * inV;
            tV0 = tV1;
            tV1 = tV2;
            tV2 = inV;
            vs[g][j] = oV_val * sigm(oV_val);
        }
        __syncthreads();

        // L2 head norm into qk[0..511]: [q | k0 | k1 | k2]
        const int w0 = half * 4;
        const float nA = rsqrtf((l2s[w0] + l2s[w0 + 1] + l2s[w0 + 2] + l2s[w0 + 3]) + 1e-6f);
        const float nB = rsqrtf((l2s[8 + w0] + l2s[8 + w0 + 1] + l2s[8 + w0 + 2] + l2s[8 + w0 + 3]) + 1e-6f);
        qk[half * GK + e] = sA * nA;
        qk[(2 + half) * GK + e] = sB * nB;
        __syncthreads();

        // 3 Householder delta steps (decay before step 0)
        const float xa = a[(size_t)t * GH + h] + db;
        const float decay = expf(-ea * (xa > 20.f ? xa : log1pf(expf(xa))));
#pragma unroll
        for (int x = 0; x < GN; x++) {
            const float* ks = qk + (1 + x) * GK;
            const float beta = sigm(b[((size_t)t * GH + h) * GN + x]);
            float mem = 0.f;
#pragma unroll
            for (int ii = 0; ii < FI; ii++) {
                if (!x)
                    s[ii] *= decay;
                mem += s[ii] * ks[i0 + ii];
            }
            red[x][g][j] = mem;
            __syncthreads();
            mem = red[x][0][j] + red[x][1][j] + red[x][2][j] + red[x][3][j];
            const float err = (vs[x][j] - mem) * beta;
#pragma unroll
            for (int ii = 0; ii < FI; ii++)
                s[ii] += ks[i0 + ii] * err;
        }

        // output, gated RMSNorm_64, and optional quant32
        float o = 0.f;
#pragma unroll
        for (int ii = 0; ii < FI; ii++)
            o += s[ii] * qk[i0 + ii];
        red[GN][g][j] = o;
        __syncthreads();

        float xv = 0.f;
        const size_t oi = ((size_t)t * GH + h) * GV + j;
        if (!g) {
            const float ov = (red[GN][0][j] + red[GN][1][j] + red[GN][2][j] + red[GN][3][j]) * scale;
            const float zv = z[oi];
            xv = ov * zv * sigm(zv);
            const float ss = warp_sum(xv * xv);
            if (!lane)
                gn_s[wid] = ss;
        }
        __syncthreads();
        if (!g) {
            const float rs = rsqrtf((gn_s[0] + gn_s[1]) / GV + eps);
            const float yv = xv * rs * onorm[h * GV + j];
            if (QUANT)
                quant32(yv, oi, aq, as);
            else
                y[oi] = yv;
        }

        if (const int c = ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * GK * GV;
#pragma unroll
            for (int ii = 0; ii < FI; ii++)
                sstore<ST>(S, sk + (size_t)(i0 + ii) * GV + j, s[ii]);
            float* ctk = tail + sbase(m, sg, cstride, c);
            ctk[oA + cA] = tA0;
            ctk[oA + stA + cA] = tA1;
            ctk[oA + 2 * stA + cA] = tA2;
            ctk[3 * FGQ + cB] = tB0;
            ctk[3 * FGQ + FGKW + cB] = tB1;
            ctk[3 * FGQ + 2 * FGKW + cB] = tB2;
            if (g < GN) {
                ctk[oV + cV] = tV0;
                ctk[oV + FGVW + cV] = tV1;
                ctk[oV + 2 * FGVW + cV] = tV2;
            }
        }
    }

#pragma unroll
    for (int ii = 0; ii < FI; ii++)
        sstore<ST>(S, sh + (size_t)(i0 + ii) * GV + j, s[ii]);
    ct0[oA + cA] = tA0;
    ct0[oA + stA + cA] = tA1;
    ct0[oA + 2 * stA + cA] = tA2;
    ct0[3 * FGQ + cB] = tB0;
    ct0[3 * FGQ + FGKW + cB] = tB1;
    ct0[3 * FGQ + 2 * FGKW + cB] = tB2;
    if (g < GN) {
        ct0[oV + cV] = tV0;
        ct0[oV + FGVW + cV] = tV1;
        ct0[oV + 2 * FGVW + cV] = tV2;
    }
}

// Two F32 projections W1[N1][K] and W2[N2][K] over X[M][K] in one launch (M <= 8, K % 4 == 0), one block per row
template <int MR>
__global__ void __launch_bounds__(256)
k_gemvf2(const float* __restrict__ W1, int N1, float* __restrict__ Y1, const float* __restrict__ W2, int N2, float* __restrict__ Y2,
         const float* __restrict__ X, int M, int K) {
    const int r = blockIdx.x, K4 = K >> 2;
    const bool second = r >= N1;
    const int row = second ? r - N1 : r;
    const float4* wr = (const float4*)((second ? W2 : W1) + (size_t)row * K);
    float acc[MR] = {};
    for (int k = threadIdx.x; k < K4; k += 256) {
        const float4 w = wr[k];
#pragma unroll
        for (int m = 0; m < MR; m++) {
            const int rm = m < M ? m : 0;
            const float4 x = ((const float4*)(X + (size_t)rm * K))[k];
            acc[m] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }

    __shared__ float s[MR][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int m = 0; m < MR; m++) {
        const float v = warp_sum(acc[m]);
        if (!lane)
            s[m][wid] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++)
            sum += s[m][i];
        (second ? Y2 : Y1)[(size_t)m * (second ? N2 : N1) + row] = sum;
    }
}

// ---- sparse MQA

// position p's page (element offset) in segment s's table
__device__ __forceinline__ size_t page_of(const Meta* m, int s, int p) {
    return (size_t)m->page[m->poff[s] + p / KP] * PE;
}

__global__ void k_kv_put(const float* k, const float* v, const float* ik, void* pages, int kvt, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t];
    const size_t base = page_of(m, m->tseg[t], p), row = base + (size_t)(p % KP) * 2 * AD;
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        stk(pages, row + d, kvt, k[(size_t)t * AD + d]);
        stk(pages, row + AD + d, kvt, v[(size_t)t * AD + d]);
    }
    for (int d = threadIdx.x; d < ID; d += blockDim.x)
        stk(pages, base + OI + (size_t)(p % KP) * ID + d, kvt, ik[(size_t)t * ID + d]);
}

// a score from the heads' w relu(q . key) (no fused multiply-adds)
__device__ __forceinline__ float head_sum(float a, float b, float c, float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

__device__ __forceinline__ float head_term(float w, float dot) {
    return __fmul_rn(w, fmaxf(dot, 0.f));
}

// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major): f16 in, f32 sums
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ uint32_t h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *(const uint32_t*)&h;
}

// 8 elements of a page (offset a multiple of 8): f16 and bf16 as they are, f32 as f16, e4m3 as f16 / 256 (exact)
__device__ __forceinline__ uint4 load8(const void* pages, size_t off, int kvt) {
    if (kvt == KV_E4M3) {
        const uint2 w = *(const uint2*)((const uint8_t*)pages + off);
        uint32_t h[4];
        h[0] = __byte_perm(w.x, 0, 0x4140);
        h[1] = __byte_perm(w.x, 0, 0x4342);
        h[2] = __byte_perm(w.y, 0, 0x4140);
        h[3] = __byte_perm(w.y, 0, 0x4342);
#pragma unroll
        for (int c = 0; c < 4; c++)
            h[c] = (h[c] + (h[c] & 0x00800080u)) << 7;
        return make_uint4(h[0], h[1], h[2], h[3]);
    }
    if (kvt != KV_F32)
        return *(const uint4*)((const uint16_t*)pages + off);
    const float4 a = *(const float4*)((const float*)pages + off), b = *(const float4*)((const float*)pages + off + 4);
    return make_uint4(h2(__float2half(a.x), __float2half(a.y)), h2(__float2half(a.z), __float2half(a.w)), h2(__float2half(b.x), __float2half(b.y)),
                      h2(__float2half(b.z), __float2half(b.w)));
}

// load8's 8 elements as f16
__device__ __forceinline__ uint4 to_f16(uint4 u, int kvt) {
    if (kvt != KV_BF16)
        return u;
    uint32_t* x = (uint32_t*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++)
        x[e] = h2(__float2half(__uint_as_float(x[e] << 16)), __float2half(__uint_as_float(x[e] & 0xffff0000u)));
    return u;
}

// The indexer's scores on the tensor cores: q's rows (a query's 4 heads) as two f16 parts (its f16 rounding, then what
// that leaves times 2048: about f32's precision) times the keys in f16, f32 sums, then the heads' w relu(dot) summed in
// order, so a query's scores have the same bits whatever else its step holds. A block per IQB queries and every IKG-th
// tile of IKT keys, a warp per 4 queries (16 rows); a tile at a time in shared memory, the next one's loads in flight; a
// run of queries of one sequence shares the keys
constexpr int IKT = 64, IQB = 32, IKR = ID + 8, IKG = 128;   // keys a tile, queries a block, a key's row in shared memory
                                                             // (padded), blocks along the keys at most

__global__ void __launch_bounds__(IQB * 8) k_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0,
                                                       int nq, const Meta* m) {
    __shared__ __align__(16) __half ks[IKT][IKR];
    const int i = threadIdx.x, lane = i & 31, r = lane >> 2, c = 2 * (lane & 3), h = r & 3;   // h: rows r's and r + 8's head
    const int jb = blockIdx.x * IKT, js = gridDim.x * IKT, q0 = blockIdx.y * IQB, q1 = min(q0 + IQB, nq);
    const int qa = q0 + (i >> 5) * 4 + (r >> 2), qb = qa + 2;   // rows r's and r + 8's queries
    int top = -1;
    for (int x = q0; x < q1; x++)
        top = max(top, m->pos[t0 + x] >= ITOP ? m->pos[t0 + x] : -1);
    if (top < jb)
        return;

    uint32_t qf[ID / 16][4] = {}, ql[ID / 16][4] = {};   // q in f16, and what that leaves of it times 2048 (rows past q1: zero)
    auto q2 = [&](int x, int d, uint32_t& hi, uint32_t& lo) {
        const float2 v = *(const float2*)(q + ((size_t)(t0 + x) * IH + h) * ID + d + c);
        const __half2 hv = __floats2half2_rn(v.x, v.y);
        const float2 hf = __half22float2(hv);
        const __half2 lv = __floats2half2_rn((v.x - hf.x) * 2048.f, (v.y - hf.y) * 2048.f);
        hi = *(const uint32_t*)&hv;
        lo = *(const uint32_t*)&lv;
    };
    float wa = 0, wb = 0;
    if (qa < q1) {
        wa = w[(size_t)(t0 + qa) * IH + h];
#pragma unroll
        for (int k = 0; k < ID / 16; k++)
            q2(qa, k * 16, qf[k][0], ql[k][0]), q2(qa, k * 16 + 8, qf[k][2], ql[k][2]);
    }
    if (qb < q1) {
        wb = w[(size_t)(t0 + qb) * IH + h];
#pragma unroll
        for (int k = 0; k < ID / 16; k++)
            q2(qb, k * 16, qf[k][1], ql[k][1]), q2(qb, k * 16 + 8, qf[k][3], ql[k][3]);
    }

    constexpr int NU = IKT * ID / 8 / (IQB * 8);   // loads of 8 elements a thread a tile
    const int base = (lane & 16) | (lane & 3);      // the lane holding head 0 of this lane's rows (+ 4 a head)
    for (int a = q0, b; a < q1; a = b) {
        const int s = m->tseg[t0 + a];
        int rt = -1;
        for (b = a; b < q1 && m->tseg[t0 + b] == s; b++)
            rt = max(rt, m->pos[t0 + b] >= ITOP ? m->pos[t0 + b] : -1);
        if (jb > rt)
            continue;

        // the last positions rows r and r + 8 score in this run (-1: none), the warp's
        const int la = qa >= a && qa < b && m->pos[t0 + qa] >= ITOP ? m->pos[t0 + qa] : -1;
        const int lb = qb >= a && qb < b && m->pos[t0 + qb] >= ITOP ? m->pos[t0 + qb] : -1;
        const int wl = __reduce_max_sync(0xffffffffu, max(la, lb));
        uint4 pre[NU];
        auto fetch = [&](int j0) {
            const size_t o = page_of(m, s, j0) + OI + (size_t)(j0 % KP) * ID;
#pragma unroll
            for (int u = 0; u < NU; u++)
                pre[u] = load8(pages, o + (size_t)(i + u * IQB * 8) * 8, kvt);
        };

        __syncthreads();
        fetch(jb);
        for (int j0 = jb; j0 <= rt; j0 += js) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < NU; u++) {
                const int e = (i + u * IQB * 8) * 8;
                *(uint4*)&ks[e / ID][e % ID] = to_f16(pre[u], kvt);   // (keys past the run's last position too: unused)
            }
            if (j0 + js <= rt)
                fetch(j0 + js);
            __syncthreads();
            for (int kg = 0; kg < IKT / 8 && j0 + kg * 8 <= wl; kg++) {
                float v[4] = {}, vl[4] = {};
                const __half* kr = &ks[kg * 8 + r][c];
#pragma unroll
                for (int k = 0; k < ID / 16; k++) {
                    const uint32_t kv[2] = { *(const uint32_t*)(kr + k * 16), *(const uint32_t*)(kr + k * 16 + 8) };
                    mma(v, qf[k], kv);
                    mma(vl, ql[k], kv);
                }
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    v[e] = fmaf(vl[e], 1.f / 2048, v[e]);
                    if (kvt == KV_E4M3)
                        v[e] *= 256.f;
                }

                // the lanes of a row's 4 heads trade terms: this one keeps fragment element h's sum
                const float tm[4] = { head_term(wa, v[0]), head_term(wa, v[1]), head_term(wb, v[2]), head_term(wb, v[3]) };
                float o = 0;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float x = head_sum(__shfl_sync(0xffffffffu, tm[e], base), __shfl_sync(0xffffffffu, tm[e], base + 4),
                                             __shfl_sync(0xffffffffu, tm[e], base + 8), __shfl_sync(0xffffffffu, tm[e], base + 12));
                    o = h == e ? x : o;
                }
                const int j = j0 + kg * 8 + c + (h & 1);
                if (j <= (h < 2 ? la : lb))
                    sc[(size_t)(h < 2 ? qa : qb) * cap + j] = o;
            }
        }
    }
}

__device__ __forceinline__ uint32_t okey(float f) {   // order-preserving
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// over the threads' bins (hist, n bins, bins b..b+per-1 a thread): the bin b with at least need values at or above it and
// fewer above; *above: the values above it
__device__ int find_bin(const uint32_t* hist, int n, int need, int* above) {
    __shared__ int res[2];
    const int per = (n + blockDim.x - 1) / blockDim.x, b0 = n - (threadIdx.x + 1) * per;   // thread 0: the top bins
    int c = 0;
    for (int b = b0; b < b0 + per; b++)
        if (b >= 0)
            c += hist[b];
    int tot;
    const int before = block_scan(c, &tot);   // the values in higher bins than this thread's
    if (before < need && before + c >= need) {
        int a = before;
        for (int b = b0 + per - 1; b >= b0; b--) {
            if (b < 0)
                continue;
            if (a + (int)hist[b] >= need) {
                res[0] = b;
                res[1] = a;
                break;
            }
            a += hist[b];
        }
    }

    __syncthreads();
    *above = res[1];
    const int r = res[0];
    __syncthreads();
    return r;
}

constexpr int TU = 8;   // values a thread loads at a time in the passes of the top-k

// the K-th largest key of key(i), i < n (n > K): its value and how many of that value to keep (the rest are above)
template <class F> __device__ void kth_key(F key, int n, int K, uint32_t* thr, int* ntie) {
    __shared__ uint32_t hist[4096];
    int need = K, above;
    uint32_t prefix = 0;
    const int shifts[3] = { 20, 8, 0 }, bits[3] = { 12, 12, 8 };
    for (int lv = 0; lv < 3; lv++) {
        const int nb = 1 << bits[lv];
        for (int i = threadIdx.x; i < nb; i += blockDim.x)
            hist[i] = 0;
        __syncthreads();
        for (int i0 = threadIdx.x; i0 < n; i0 += TU * blockDim.x) {
            uint32_t k[TU];
#pragma unroll
            for (int u = 0; u < TU; u++)
                k[u] = i0 + u * blockDim.x < n ? key(i0 + u * blockDim.x) : 0;
#pragma unroll
            for (int u = 0; u < TU; u++)
                if (i0 + u * blockDim.x < n && (lv == 0 || (k[u] >> (shifts[lv] + bits[lv])) == prefix))
                    atomicAdd(&hist[(k[u] >> shifts[lv]) & (nb - 1)], 1u);
        }

        __syncthreads();
        const int b = find_bin(hist, nb, need, &above);
        need -= above;
        prefix = prefix << bits[lv] | (uint32_t)b;
    }

    *thr = prefix;
    *ntie = need;
}

// keep(i) for i < n: the values above thr and the first ntie equal to it; emit(i, rank) in order of i. Each warp takes a
// stretch of whole rounds of 32 values: a pass counts its values above thr and equal to it, a second ranks them from its
// ballots and the counts of the stretches before
template <class F, class E> __device__ void collect(F key, int n, uint32_t thr, int ntie, E emit) {
    __shared__ int cg[32], ce[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int per = (n + nw * 32 - 1) / (nw * 32) * 32, s0 = w * per, s1 = min(n, s0 + per);
    const unsigned lt = (1u << lane) - 1;
    int ng = 0, ne = 0;
    for (int i0 = s0 + lane; i0 - lane < s1; i0 += TU * 32) {
        uint32_t k[TU];
#pragma unroll
        for (int u = 0; u < TU; u++)
            k[u] = i0 + u * 32 < s1 ? key(i0 + u * 32) : 0;
#pragma unroll
        for (int u = 0; u < TU; u++) {
            ng += i0 + u * 32 < s1 && k[u] > thr;
            ne += i0 + u * 32 < s1 && k[u] == thr;
        }
    }
    for (int o = 16; o; o >>= 1) {
        ng += __shfl_xor_sync(0xffffffffu, ng, o);
        ne += __shfl_xor_sync(0xffffffffu, ne, o);
    }
    if (!lane) {
        cg[w] = ng;
        ce[w] = ne;
    }

    __syncthreads();
    ng = ne = 0;
    for (int x = 0; x < w; x++) {
        ng += cg[x];
        ne += ce[x];
    }
    for (int i0 = s0 + lane; i0 - lane < s1; i0 += TU * 32) {
        uint32_t k[TU];
#pragma unroll
        for (int u = 0; u < TU; u++)
            k[u] = i0 + u * 32 < s1 ? key(i0 + u * 32) : 0;
#pragma unroll
        for (int u = 0; u < TU; u++) {
            const int i = i0 + u * 32;
            const bool gt = i < s1 && k[u] > thr, eq = i < s1 && k[u] == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            const int rg = ng + __popc(bg & lt), re = ne + __popc(be & lt);
            if (gt)
                emit(i, rg + min(re, ntie));
            else if (eq && re < ntie)
                emit(i, rg + re);
            ng += __popc(bg);
            ne += __popc(be);
        }
    }
}

__global__ void __launch_bounds__(1024) k_idx_top(const float* sc, int cap, int* sel, int t0, const Meta* m) {
    const int qi = blockIdx.x, t = t0 + qi, p = m->pos[t];
    if (p < ITOP)
        return;

    int* o = sel + (size_t)t * ITOP;
    const float* x = sc + (size_t)qi * cap;
    auto key = [x](int i) { return okey(x[i]); };
    uint32_t thr;
    int ntie;
    kth_key(key, p + 1, ITOP, &thr, &ntie);
    collect(key, p + 1, thr, ntie, [o](int i, int r) { o[r] = i; });
}

// Attention as flash attention on the tensor cores (as rt/glm.cu's): a block per (token, split of the keys), 32 keys a
// tile; a warp owns 32 of the 256 dims in q.K and in P V (K, V f16 in shared memory, rows padded against bank conflicts),
// two heads in the softmax between (a key a lane). Its keys: the positions 0 .. p (p < 2048), else the selected ones,
// their pages' rows looked up first
constexpr int AT = 32, AW = 32, AR = AD + 8;   // keys a tile, dims a warp, a K or V row in shared memory
struct AttnMem {
    __half kv[AT][AR];          // reused between K (q.K) and V (P V) to keep shared memory compact
    float s[AD / AW][AH][AT];   // the warps' parts of the scores
    __half p[AH][AT];
    float f[AH];                // what the tile's new maximum leaves of the sums so far
    uint32_t row[ITOP];         // the block's keys: page * KP + row
};

__global__ void __launch_bounds__(256) k_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, const Meta* m) {
    extern __shared__ __align__(16) char smem[];
    AttnMem& M = *(AttnMem*)smem;
    const int t = blockIdx.y, ns = gridDim.z, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int r = lane >> 2, c = 2 * (lane & 3), d0 = w * AW;   // a fragment's row (and row + 8), its pair of columns
    const int p = m->pos[t], s = m->tseg[t];
    const bool dense = p < ITOP;
    const int nk = dense ? p + 1 : ITOP;
    const int k0 = (int)((int64_t)nk * blockIdx.z / ns), k1 = (int)((int64_t)nk * (blockIdx.z + 1) / ns);
    const int* st = sel + (size_t)t * ITOP;

    uint32_t qa[AW / 16][4];
    const float* qh = q + (size_t)t * AH * AD + d0 + c;
    auto q2 = [qh](int h, int d) {
        const __half2 v = __floats2half2_rn(qh[h * AD + d] * (1.f / 16), qh[h * AD + d + 1] * (1.f / 16));   // 1 / sqrt(256)
        return *(const uint32_t*)&v;
    };
#pragma unroll
    for (int k = 0; k < AW / 16; k++) {
        qa[k][0] = q2(r, k * 16);
        qa[k][1] = q2(r + 8, k * 16);
        qa[k][2] = q2(r, k * 16 + 8);
        qa[k][3] = q2(r + 8, k * 16 + 8);
    }

    float acc[AW / 8][4] = {}, mx[AH / 8], l[AH / 8] = {};
#pragma unroll
    for (int j = 0; j < AH / 8; j++)
        mx[j] = -1e30f;

    for (int x = k0 + i; x < k1; x += blockDim.x) {
        const int pk = dense ? x : st[x];
        M.row[x - k0] = (uint32_t)m->page[m->poff[s] + pk / KP] * KP + pk % KP;
    }

    // half-tile in registers (4 keys x 8 elems/thread): fetch V(kb) during q.K + softmax, fetch K(kb + AT) during P V
    constexpr int NU = AT * (AD / 8) / 256, KS = 256 / (AD / 8);
    const int lk = i / (AD / 8), ld = i % (AD / 8) * 8;
    uint4 pre[NU];
    auto fetch = [&](int kb, int off) {
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int x = kb + lk + u * KS;
            pre[u] = make_uint4(0, 0, 0, 0);
            if (x < k1) {
                const uint32_t rw = M.row[x - k0];
                pre[u] = load8(pages, (size_t)(rw / KP) * PE + (size_t)(rw % KP) * 2 * AD + off + ld, kvt);
            }
        }
    };

    __syncthreads();
    if (k0 < k1)
        fetch(k0, 0);
    for (int kb = k0; kb < k1; kb += AT) {
        const int nt = min(AT, k1 - kb);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++)
            *(uint4*)&M.kv[lk + u * KS][ld] = to_f16(pre[u], kvt);
        fetch(kb, AD);
        __syncthreads();
#pragma unroll
        for (int kg = 0; kg < AT / 8; kg++) {   // q.K
            float v[4] = {};
            const __half* kr = &M.kv[kg * 8 + r][d0 + c];
#pragma unroll
            for (int k = 0; k < AW / 16; k++) {
                const uint32_t kv[2] = { *(const uint32_t*)(kr + k * 16), *(const uint32_t*)(kr + k * 16 + 8) };
                mma(v, qa[k], kv);
            }

            float *a = &M.s[w][r][kg * 8 + c], *b = &M.s[w][r + 8][kg * 8 + c];
            a[0] = v[0], a[1] = v[1], b[0] = v[2], b[1] = v[3];
        }

        __syncthreads();
#pragma unroll
        for (int j = 0; j < AH / 8; j++) {   // the softmax under a running maximum
            const int h = w * (AH / 8) + j;
            float v = 0;
#pragma unroll
            for (int x = 0; x < AD / AW; x++)
                v += M.s[x][h][lane];
            if (kvt == KV_E4M3)
                v *= 256.f;
            float tm = lane < nt ? v : -1e30f;
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            tm = fmaxf(tm, mx[j]);
            const float f = expf(mx[j] - tm);
            const __half e = __float2half(lane < nt ? expf(v - tm) : 0.f);
            M.p[h][lane] = e;
            l[j] = l[j] * f + warp_sum(__half2float(e));
            mx[j] = tm;
            if (!lane)
                M.f[h] = f;
        }

        // K is dead after softmax's barrier: stage V into M.kv and prefetch K(kb + AT) during P V
#pragma unroll
        for (int u = 0; u < NU; u++)
            *(uint4*)&M.kv[lk + u * KS][ld] = to_f16(pre[u], kvt);
        if (kb + AT < k1)
            fetch(kb + AT, 0);
        __syncthreads();
        uint32_t pa[AT / 16][4];
        const float f0 = M.f[r], f1 = M.f[r + 8];
#pragma unroll
        for (int n = 0; n < AW / 8; n++)
            acc[n][0] *= f0, acc[n][1] *= f0, acc[n][2] *= f1, acc[n][3] *= f1;
#pragma unroll
        for (int k = 0; k < AT / 16; k++) {
            pa[k][0] = *(const uint32_t*)&M.p[r][k * 16 + c];
            pa[k][1] = *(const uint32_t*)&M.p[r + 8][k * 16 + c];
            pa[k][2] = *(const uint32_t*)&M.p[r][k * 16 + 8 + c];
            pa[k][3] = *(const uint32_t*)&M.p[r + 8][k * 16 + 8 + c];
        }
#pragma unroll
        for (int k = 0; k < AT / 16; k++)   // P V
#pragma unroll
            for (int np = 0; np < AW / 16; np++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, &M.kv[k * 16 + (lane & 15)][d0 + np * 16 + ((lane >> 4) << 3)]);
                const uint32_t kv0[2] = { b0, b1 }, kv1[2] = { b2, b3 };
                mma(acc[np * 2], pa[k], kv0);
                mma(acc[np * 2 + 1], pa[k], kv1);
            }
    }

    // rows of 256 sums over their weights' sum, or (split keys) the partial sums, their maximum and weight for k_attn_join
    static_assert(AH / 8 == 2, "two heads a warp");
    __syncthreads();
    if (ns == 1) {
        if (lane < 2)
            M.f[w * 2 + lane] = 1 / (lane ? l[1] : l[0]);
        __syncthreads();
    } else if (lane < 2) {
        float* pp = part + (((size_t)t * AH + w * 2 + lane) * ns + blockIdx.z) * (AD + 2);
        pp[AD] = lane ? mx[1] : mx[0];
        pp[AD + 1] = lane ? l[1] : l[0];
    }

    const float ks = kvt == KV_E4M3 ? 256.f : 1.f;
#pragma unroll
    for (int x = 0; x < 2; x++) {
        const int h = r + 8 * x;
        const float f = (ns == 1 ? M.f[h] : 1.f) * ks;
        float* o = ns == 1 ? out + ((size_t)t * AH + h) * AD : part + (((size_t)t * AH + h) * ns + blockIdx.z) * (AD + 2);
#pragma unroll
        for (int n = 0; n < AW / 8; n++) {
            o[d0 + n * 8 + c] = acc[n][2 * x] * f;
            o[d0 + n * 8 + c + 1] = acc[n][2 * x + 1] * f;
        }
    }
}

constexpr int NSPLIT = 32;   // key splits at most

// a block per (token, head), a thread per dim
__global__ void __launch_bounds__(AD) k_attn_join(const float* part, float* out, int ns) {
    __shared__ float mz[NSPLIT], lz[NSPLIT];
    const int th = blockIdx.x, d = threadIdx.x;   // token * AH + head, dim
    const float* pp = part + (size_t)th * ns * (AD + 2);
    if (d < ns) {
        mz[d] = pp[d * (AD + 2) + AD];
        lz[d] = pp[d * (AD + 2) + AD + 1];
    }

    __syncthreads();
    float M = -1e30f, L = 0, a = 0;
    for (int z = 0; z < ns; z++)
        M = fmaxf(M, mz[z]);
#pragma unroll 8
    for (int z = 0; z < ns; z++) {
        const float f = expf(mz[z] - M);
        L += lz[z] * f;
        a += pp[z * (AD + 2) + d] * f;
    }
    out[(size_t)th * AD + d] = a / L;
}

__global__ void k_layernorm(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    const float* r = x + (size_t)blockIdx.x * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += r[i];
    const float mean = block_sum(s) / n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += (r[i] - mean) * (r[i] - mean);
    const float rs = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(size_t)blockIdx.x * n + i] = (r[i] - mean) * rs * w[i] + b[i];
}

__global__ void k_layernorm_quant(const float* x, const float* w, const float* b, int8_t* aq, float* as, int n, float eps) {
    const float* r = x + (size_t)blockIdx.x * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += r[i];
    const float mean = block_sum(s) / n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += (r[i] - mean) * (r[i] - mean);
    const float rs = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        quant32((r[i] - mean) * rs * w[i] + b[i], (size_t)blockIdx.x * n + i, aq, as);
}

// ---- FFN

// a warp per token, 16 experts a lane; MARK: also mark pos[i] = slot[ids[i]] and count *nmiss (long steps, no k_moe_plan)
template <bool MARK>
__global__ void k_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* pos, int* nmiss) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float s[NE / 32], v[NE / 32];
#pragma unroll
    for (int j = 0; j < NE / 32; j++) {
        const int e = j * 32 + lane;
        s[j] = sigm(lg[(size_t)t * NE + e]);
        v[j] = rankable(s[j] + b[e]);
    }

    float top[MK];
    int ix[MK];
    for (int k = 0; k < MK; k++) {
        float bv = -INFINITY, bs = 0;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < NE / 32; j++)
            if (v[j] > bv) {
                bv = v[j];
                bs = s[j];
                bi = j * 32 + lane;
            }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bs = os;
                bi = oi;
            }
        }

        top[k] = bs;
        ix[k] = bi;
#pragma unroll
        for (int j = 0; j < NE / 32; j++)
            if (bi == j * 32 + lane)
                v[j] = -INFINITY;
    }

    if (!lane) {
        float sum = 0;
        for (int k = 0; k < MK; k++)
            sum += top[k];
        sum = fmaxf(sum, FLT_MIN);
        [[maybe_unused]] int miss = 0;
        for (int k = 0; k < MK; k++) {
            ids[t * MK + k] = ix[k];
            wts[t * MK + k] = top[k] / sum * scale;
            if constexpr (MARK) {
                const int p = slot[ix[k]];
                pos[t * MK + k] = p;
                miss += p < 0;
            }
        }
        if constexpr (MARK)
            if (miss)
                atomicAdd(nmiss, miss);
    }
}

// as rt/ops.cu's moe_plan: one block of NE threads, groups of resident experts (ascending id), their rows, pos per
// assignment. Each group's rows in token order (k_gemv_g's passes of 8 make a row's bits depend on its place in the
// group, so it is the same place in every run): one warp places 32 assignments at a time, each at its expert's next
// row plus its rank among the warp's assignments of that expert
__global__ void __launch_bounds__(NE) k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos,
                                                 int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        const int x = ids[i];
        const bool res = slot[x] >= 0;
        atomicAdd(res ? &cnt[x] : &miss, 1);
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    sc[e] = cnt[e] * 1024 + (cnt[e] > 0);   // inclusive scan of (rows, groups) packed
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e >= o ? sc[e - o] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }

    const int x = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = x & 1023, o = x >> 10;
    base[e] = o;
    if (cnt[e]) {
        gslot[g] = slot[e];
        off[g] = o;
    }

    if (e == NE - 1) {
        *ng = sc[e] & 1023;
        off[sc[e] & 1023] = sc[e] >> 10;
    }

    __syncthreads();
    if (e >= 32)
        return;

    for (int c = 0; c < n; c += 32) {
        const int i = c + e, x = i < n && slot[ids[i]] >= 0 ? ids[i] : -1;   // the assignment's expert if resident, else -1
        const unsigned peers = __match_any_sync(0xffffffffu, x < 0 ? NE + e : x);
        const int p = x < 0 ? -1 : base[x] + __popc(peers & ((1u << e) - 1));
        __syncwarp();
        if (x >= 0 && (peers >> e) == 1)   // the expert's last lane
            base[x] += __popc(peers);
        __syncwarp();
        if (i < n) {
            pos[i] = p;
            if (p >= 0)
                rows[p] = i / MK;
        }
    }
}

__global__ void k_relu2(const float* x, float* h, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(c * tanhf(x[i] / c), 0.f);
        h[i] = r * r;
    }
}

__global__ void __launch_bounds__(256) k_relu2_quant(const float* __restrict__ x, int8_t* __restrict__ aq, float* __restrict__ as, size_t n,
                                                     float c, const int* rn, int r0, int cols) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n || (rn && i >= (size_t)max(*rn - r0, 0) * cols))
        return;

    const float xi = x[i];
    float h = 0.f;
    if (xi > 0.f) {
        const float r = c * tanhf(xi / c);
        h = r * r;
    }
    quant32(h, i, aq, as);
}

__global__ void k_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * DL)
        return;

    const int t = (int)(i / DL), d = (int)(i % DL);
    float s = 0;
    for (int k = 0; k < MK; k++) {
        const int p = pos[t * MK + k];
        if (p >= 0)
            s += wts[t * MK + k] * yd[(size_t)p * DL + d];
    }

    yg[i] = s;
}

__global__ void __launch_bounds__(256)
    k_moe_scatter(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* yg) {
    const int u = blockIdx.x, e0 = start[u], e1 = start[u + 1];
    float* y = yg + (size_t)tok[u] * DL;
    for (int d = threadIdx.x; d < DL; d += blockDim.x) {
        float s = 0;
        for (int e = e0; e < e1; e++)
            s += wts[ent[2 * e]] * yd[(size_t)ent[2 * e + 1] * DL + d];
        y[d] += s;
    }
}

// m5n_lot_plan's: a chunk's assignments to resident experts counted by expert (a block a chunk)
__global__ void __launch_bounds__(NE) k_lot_count(const int* ids, const int* slot, int n, int* lcnt) {
    __shared__ int h[NE];
    h[threadIdx.x] = 0;
    __syncthreads();
    const int a0 = blockIdx.x * M5N_LOT_TOKENS * MK, a1 = min(n, a0 + M5N_LOT_TOKENS * MK);
    for (int i = a0 + threadIdx.x; i < a1; i += NE) {
        const int x = ids[i];
        if (slot[x] >= 0)
            atomicAdd(&h[x], 1);
    }

    __syncthreads();
    lcnt[(size_t)blockIdx.x * NE + threadIdx.x] = h[threadIdx.x];
}

// the experts' rows (lcnt becomes each chunk's first row in its expert), their first rows gb on the axis, the lots' groups
__global__ void __launch_bounds__(NE)
    k_lot_plan(const int* slot, int nch, int LA, int nl, int* lcnt, int* gb, int* lng, int* lgs, int* loff, int* rn) {
    __shared__ int sc[NE], first[M5N_NLOT_MAX];
    const int e = threadIdx.x;
    int cnt = 0;
    for (int c = 0; c < nch; c++) {
        int* p = lcnt + (size_t)c * NE + e;
        const int v = *p;
        *p = cnt;
        cnt += v;
    }

    sc[e] = cnt * 1024 + (cnt > 0);   // inclusive scan of (rows, experts with rows) packed
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e >= o ? sc[e - o] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }

    const int x = sc[e] - cnt * 1024 - (cnt > 0), g0 = x >> 10, rk = x & 1023, g1 = g0 + cnt, tot = sc[NE - 1] >> 10;
    gb[e] = g0;
    if (!e)
        *rn = tot;
    if (cnt)
        for (int k = g0 / LA; k <= (g1 - 1) / LA; k++)
            if (k * LA >= g0)   // the expert holding the lot's first row
                first[k] = rk;
    __syncthreads();
    if (cnt)
        for (int k = g0 / LA; k <= (g1 - 1) / LA; k++) {
            const int b = k * LA, end = min(b + LA, tot), gi = rk - first[k];
            lgs[(size_t)k * NE + gi] = slot[e];
            loff[(size_t)k * (NE + 1) + gi] = max(g0, b) - b;
            if (g1 >= end) {   // the lot's last expert
                lng[k] = gi + 1;
                loff[(size_t)k * (NE + 1) + gi + 1] = end - b;
            }
        }
    for (int k = (tot + LA - 1) / LA + e; k < nl; k += NE)   // the lots past the rows: empty
        lng[k] = 0;
}

// each chunk's assignments placed on the axis in token order (a warp a chunk, as k_moe_plan's)
__global__ void __launch_bounds__(32)
    k_lot_place(const int* ids, const int* slot, int n, const int* lcnt, const int* gb, int* pos, int* rows) {
    __shared__ int base[NE];
    const int lane = threadIdx.x, a0 = blockIdx.x * M5N_LOT_TOKENS * MK, a1 = min(n, a0 + M5N_LOT_TOKENS * MK);
    for (int e = lane; e < NE; e += 32)
        base[e] = gb[e] + lcnt[(size_t)blockIdx.x * NE + e];
    __syncwarp();
    for (int c = a0; c < a1; c += 32) {
        const int i = c + lane, x = i < a1 && slot[ids[i]] >= 0 ? ids[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, x < 0 ? NE + lane : x);
        const int p = x < 0 ? -1 : base[x] + __popc(peers & ((1u << lane) - 1));
        __syncwarp();
        if (x >= 0 && (peers >> lane) == 1)   // the expert's last lane
            base[x] += __popc(peers);
        __syncwarp();
        if (i < a1) {
            pos[i] = p;
            if (p >= 0)
                rows[p] = i / MK;
        }
    }
}

__global__ void k_lot_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, int lo, int LA, const int* rn,
                             bool first) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * DL || (!first && lo >= *rn))
        return;

    const int t = (int)(i / DL), d = (int)(i % DL);
    float s = 0;
    bool hit = false;
    for (int k = 0; k < MK; k++) {
        const int p = pos[t * MK + k] - lo;
        if (p >= 0 && p < LA) {
            s += wts[t * MK + k] * yd[(size_t)p * DL + d];
            hit = true;
        }
    }

    if (first)
        yg[i] = s;
    else if (hit)   // (a token with no rows in the lot: yg as it is)
        yg[i] += s;
}

__global__ void k_latent_norm(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, float* out) {
    const int t = blockIdx.x;
    const bool miss = *nmiss;
    float y[DL / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const size_t i = (size_t)t * DL + threadIdx.x + k * 256;
        y[k] = (yg ? yg[i] : 0.f) + (miss ? yr[i] : 0.f);
        ss += y[k] * y[k];
    }

    const float rs = rsqrtf(block_sum(ss) / DL + eps);
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const int i = threadIdx.x + k * 256;
        out[(size_t)t * DL + i] = y[k] * rs * w[i];
    }
}

__global__ void k_latent_norm_quant(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, int8_t* aq, float* as) {
    const int t = blockIdx.x;
    const bool miss = *nmiss;
    float y[DL / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const size_t i = (size_t)t * DL + threadIdx.x + k * 256;
        y[k] = (yg ? yg[i] : 0.f) + (miss ? yr[i] : 0.f);
        ss += y[k] * y[k];
    }

    const float rs = rsqrtf(block_sum(ss) / DL + eps);
#pragma unroll
    for (int k = 0; k < DL / 256; k++) {
        const int i = threadIdx.x + k * 256;
        quant32(y[k] * rs * w[i], (size_t)t * DL + i, aq, as);
    }
}

// ---- prefill parallel-in-T conv4 + SiLU (+ optional fused L2 head norm over 128 channels = GK)

constexpr int CONV_CT = 64, CONV_BS = 128;

__device__ __forceinline__ float conv_silu_act(float o) {
    return o * (1.f / (1.f + __expf(-o)));   // matches rt/ops.cu sigm()
}

// snapshot each tile's 3-token entry halo (and ending tails of segments from earlier tiles) before in-place conv
__global__ void __launch_bounds__(CONV_BS) k_conv_halo(const float* __restrict__ x, const float* __restrict__ tail, size_t tstride,
                                                       float* __restrict__ tmp, int T, int C, int ntiles, const Meta* __restrict__ m) {
    const int c = blockIdx.x * CONV_BS + threadIdx.x;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_CT;
    const int t1 = t0 + CONV_CT < T ? t0 + CONV_CT : T;
    const int s = m->tseg[t0];
    const int sb = m->s0[s], se = sb + m->sn[s];
    const float* tl = tail + sbase(m, s, tstride, 0);

    float* hdst = tmp + (size_t)tb * 3 * C + c;
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int src = t0 - 3 + r;
        hdst[(size_t)r * C] = src < sb ? tl[(size_t)(3 - (sb - src)) * C + c] : x[(size_t)src * C + c];
    }

    if (sb < t0 && se <= t1) {
        float* fdst = tmp + (size_t)(ntiles + tb) * 3 * C + c;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const int src = se - 3 + r;
            fdst[(size_t)r * C] = src < sb ? tl[(size_t)(3 - (sb - src)) * C + c] : x[(size_t)src * C + c];
        }
    }
}

__device__ __forceinline__ float conv_l2(float y, float (*sm)[4], int parity) {
    const float ws = warp_sum(y * y);
    if (!(threadIdx.x & 31))
        sm[parity][threadIdx.x >> 5] = ws;
    __syncthreads();
    const float ss = (sm[parity][0] + sm[parity][2]) + (sm[parity][1] + sm[parity][3]);
    return y * rsqrtf(ss + 1e-6f);
}

// parallel-in-T conv4 + SiLU + the L2 head norm (double-buffered 4-warp reduction, bit-identical to block_sum)
__global__ void __launch_bounds__(CONV_BS) k_conv_silu_par(float* __restrict__ x, float* __restrict__ tail, size_t tstride,
                                                           const float* __restrict__ w, const float* __restrict__ tmp, int T, int C,
                                                           const Meta* __restrict__ m) {
    const int c = blockIdx.x * CONV_BS + threadIdx.x;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_CT;
    const int t1 = t0 + CONV_CT < T ? t0 + CONV_CT : T;

    const float* hsrc = tmp + (size_t)tb * 3 * C + c;
    float h0 = hsrc[0], h1 = hsrc[C], h2 = hsrc[(size_t)2 * C];
    const float w0 = w[(size_t)c * 4], w1 = w[(size_t)c * 4 + 1], w2 = w[(size_t)c * 4 + 2], w3 = w[(size_t)c * 4 + 3];

    __shared__ float sm[2][4];
    const int seg0 = m->tseg[t0];
    const int sb0 = m->s0[seg0], se0 = sb0 + m->sn[seg0];
    constexpr int U = 4;

    if (sb0 <= t0 && se0 >= t1 && m->ckpt[seg0] < 0) {
        for (int b = t0; b < t1; b += U) {
            float nx[U];
#pragma unroll
            for (int i = 0; i < U; i++)
                nx[i] = b + i < t1 ? x[(size_t)(b + i) * C + c] : 0.f;
#pragma unroll
            for (int i = 0; i < U; i++) {
                const int t = b + i;
                if (t >= t1)
                    break;
                const float in = nx[i];
                const float o = w0 * h0 + w1 * h1 + w2 * h2 + w3 * in;
                h0 = h1;
                h1 = h2;
                h2 = in;
                x[(size_t)t * C + c] = conv_l2(conv_silu_act(o), sm, i & 1);
            }
        }
        if (sb0 == t0 && se0 == t1) {
            float* tl = tail + sbase(m, seg0, tstride, 0);
            tl[c] = h0;
            tl[C + c] = h1;
            tl[(size_t)2 * C + c] = h2;
        }
        return;
    }

    for (int b = t0; b < t1; b += U) {
        float nx[U];
#pragma unroll
        for (int i = 0; i < U; i++)
            nx[i] = b + i < t1 ? x[(size_t)(b + i) * C + c] : 0.f;
#pragma unroll
        for (int i = 0; i < U; i++) {
            const int t = b + i;
            if (t >= t1)
                break;
            const int s = m->tseg[t];
            const int sb = m->s0[s], se = sb + m->sn[s];
            if (t > t0 && t == sb) {
                const float* tl = tail + sbase(m, s, tstride, 0);
                h0 = tl[c];
                h1 = tl[C + c];
                h2 = tl[(size_t)2 * C + c];
            }
            const float in = nx[i];
            const float o = w0 * h0 + w1 * h1 + w2 * h2 + w3 * in;
            h0 = h1;
            h1 = h2;
            h2 = in;
            x[(size_t)t * C + c] = conv_l2(conv_silu_act(o), sm, i & 1);
            if (const int k = ckpt_ahead(m, s, t)) {
                float* ck = tail + sbase(m, s, tstride, k);
                ck[c] = h0;
                ck[C + c] = h1;
                ck[(size_t)2 * C + c] = h2;
            }
            if (t == se - 1 && sb >= t0) {
                float* tl = tail + sbase(m, s, tstride, 0);
                tl[c] = h0;
                tl[C + c] = h1;
                tl[(size_t)2 * C + c] = h2;
            }
        }
    }
}

// commit final tails of segments that crossed from an earlier tile and ended in tile tb
__global__ void __launch_bounds__(CONV_BS) k_conv_tail_commit(float* __restrict__ tail, size_t tstride, const float* __restrict__ tmp,
                                                              int T, int C, int ntiles, const Meta* __restrict__ m) {
    const int c = blockIdx.x * CONV_BS + threadIdx.x;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_CT;
    const int t1 = t0 + CONV_CT < T ? t0 + CONV_CT : T;
    const int s = m->tseg[t0];
    const int sb = m->s0[s], se = sb + m->sn[s];
    if (sb < t0 && se <= t1) {
        const float* fsrc = tmp + (size_t)(ntiles + tb) * 3 * C + c;
        float* tl = tail + sbase(m, s, tstride, 0);
        tl[c] = fsrc[0];
        tl[C + c] = fsrc[C];
        tl[(size_t)2 * C + c] = fsrc[(size_t)2 * C];
    }
}

// ---- MTP

// a block a row: Q8_0 blocks of 32 (an f16 scale, 32 int8), 34 bytes each
__global__ void k_embed_q8(const uint8_t* tab, const int* ids, float* out) {
    const uint8_t* r = tab + (size_t)ids[blockIdx.x] * (D / 32 * 34);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t* b = r + i / 32 * 34;
        out[(size_t)blockIdx.x * D + i] = __half2float(*(const __half*)b) * (float)(int8_t)b[2 + i % 32];
    }
}

}   // namespace

void m5n_read(const float* R, const float* lg, const float* w, float eps, float* out, int T, cudaStream_t st) {
    cu_launch(k_read, T, 256, 0, st, R, (const int*)nullptr, lg, w, eps, out);
}

void m5n_read_quant(const float* R, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as, int T, cudaStream_t st) {
    if (out)
        cu_launch(k_read_quant<true>, T, 256, 0, st, R, lg, w, eps, out, aq, as);
    else
        cu_launch(k_read_quant<false>, T, 256, 0, st, R, lg, w, eps, out, aq, as);
}

void m5n_read_rows(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out, int n, cudaStream_t st) {
    cu_launch(k_read, n, 256, 0, st, R, idx, lg, w, eps, out);
}

void m5n_write(float* R, const float* y, const float* y2, const float* wl, const float* rl, int T, cudaStream_t st) {
    cu_launch(k_write, dim3(D / 256, T), 256, 0, st, R, y, y2, wl, rl);
}

template <int ST>
static void gdp_wy_launch(const float* q, const float* k, const float* v, const float* a, const float* b, const float* A_log,
                          const float* dtb, void* S, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st) {
    cudaFuncSetAttribute(k_gdp_wy<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(WyMem));
    cu_launch(k_gdp_wy<ST>, dim3(GH * (GV / GV_BLK), segs(T)), 256, sizeof(WyMem), st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
}

void m5n_gdp(const float* q, const float* k, const float* v, const float* a, const float* b, const float* A_log, const float* dtb, void* S,
             int sfmt, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st) {
    if (T >= 64) {
        if (sfmt == 1)
            gdp_wy_launch<1>(q, k, v, a, b, A_log, dtb, S, sstride, y, T, m, st);
        else if (sfmt == 2)
            gdp_wy_launch<2>(q, k, v, a, b, A_log, dtb, S, sstride, y, T, m, st);
        else
            gdp_wy_launch<0>(q, k, v, a, b, A_log, dtb, S, sstride, y, T, m, st);
        return;
    }
    const dim3 g(GH * (GV / GJ), segs(T));
    if (sfmt == 1)
        cu_launch(k_gdp<1>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
    else if (sfmt == 2)
        cu_launch(k_gdp<2>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
    else
        cu_launch(k_gdp<0>, g, GJ * GG, 0, st, q, k, v, a, b, A_log, dtb, S, sstride, y, m);
}

void m5n_gate_norm(const float* o, const float* z, const float* w, float eps, float* y, int T, cudaStream_t st) {
    cu_launch(k_gate_norm, blocks((size_t)T * GH, 8), 256, 0, st, o, z, w, eps, y, T * GH);
}

void m5n_gate_norm_quant(const float* o, const float* z, const float* w, float eps, int8_t* aq, float* as, int T, cudaStream_t st) {
    cu_launch(k_gate_norm_quant, blocks((size_t)T * GH, 8), 256, 0, st, o, z, w, eps, aq, as, T * GH);
}

template <bool QUANT>
static void gdp_fused_q(const float* q, const float* k, const float* v, const float* a, const float* b, const float* z, const float* cq,
                        const float* ck, const float* cv, const float* A_log, const float* dtb, const float* onorm, float eps, float* tail,
                        size_t cstride, void* S, int sfmt, size_t sstride, float* y, int8_t* aq, float* as, int T, const Meta* m,
                        cudaStream_t st) {
    const dim3 g(GH, segs(T));
    if (sfmt == 1)
        cu_launch(k_gdp_fused<1, QUANT>, g, 256, 0, st, q, k, v, a, b, z, cq, ck, cv, A_log, dtb, onorm, eps, tail, cstride, S, sstride, y,
                  aq, as, m);
    else if (sfmt == 2)
        cu_launch(k_gdp_fused<2, QUANT>, g, 256, 0, st, q, k, v, a, b, z, cq, ck, cv, A_log, dtb, onorm, eps, tail, cstride, S, sstride, y,
                  aq, as, m);
    else
        cu_launch(k_gdp_fused<0, QUANT>, g, 256, 0, st, q, k, v, a, b, z, cq, ck, cv, A_log, dtb, onorm, eps, tail, cstride, S, sstride, y,
                  aq, as, m);
}

void m5n_gdp_fused(const float* q, const float* k, const float* v, const float* a, const float* b, const float* z, const float* cq,
                   const float* ck, const float* cv, const float* A_log, const float* dtb, const float* onorm, float eps, float* tail,
                   size_t cstride, void* S, int sfmt, size_t sstride, float* y, int8_t* aq, float* as, int T, const Meta* m,
                   cudaStream_t st) {
    if (aq)
        gdp_fused_q<true>(q, k, v, a, b, z, cq, ck, cv, A_log, dtb, onorm, eps, tail, cstride, S, sfmt, sstride, y, aq, as, T, m, st);
    else
        gdp_fused_q<false>(q, k, v, a, b, z, cq, ck, cv, A_log, dtb, onorm, eps, tail, cstride, S, sfmt, sstride, y, aq, as, T, m, st);
}

void m5n_gemvf2(const float* W1, int N1, float* Y1, const float* W2, int N2, float* Y2, const float* X, int M, int K, cudaStream_t st) {
    const int n = N1 + N2;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = M - m0 < 8 ? M - m0 : 8;
        const float* Xm = X + (size_t)m0 * K;
        float *Y1m = Y1 + (size_t)m0 * N1, *Y2m = Y2 + (size_t)m0 * N2;
        if (mm <= 1)
            cu_launch(k_gemvf2<1>, n, 256, 0, st, W1, N1, Y1m, W2, N2, Y2m, Xm, mm, K);
        else if (mm <= 2)
            cu_launch(k_gemvf2<2>, n, 256, 0, st, W1, N1, Y1m, W2, N2, Y2m, Xm, mm, K);
        else if (mm <= 4)
            cu_launch(k_gemvf2<4>, n, 256, 0, st, W1, N1, Y1m, W2, N2, Y2m, Xm, mm, K);
        else
            cu_launch(k_gemvf2<8>, n, 256, 0, st, W1, N1, Y1m, W2, N2, Y2m, Xm, mm, K);
    }
}

void m5n_conv_silu_par(float* x, float* tail, size_t tstride, const float* w, float* tmp, int T, int C, const Meta* m,
                       cudaStream_t st) {
    if (T <= 0)
        return;
    const int ntiles = (int)blocks(T, CONV_CT);
    const dim3 g((unsigned)(C / CONV_BS), (unsigned)ntiles);
    cu_launch(k_conv_halo, g, CONV_BS, 0, st, x, tail, tstride, tmp, T, C, ntiles, m);
    cu_launch(k_conv_silu_par, g, CONV_BS, 0, st, x, tail, tstride, w, tmp, T, C, m);
    if (ntiles > 1)
        cu_launch(k_conv_tail_commit, g, CONV_BS, 0, st, tail, tstride, tmp, T, C, ntiles, m);
}

void m5n_kv_put(const float* k, const float* v, const float* ik, void* pages, int kvt, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kv_put, T, 128, 0, st, k, v, ik, pages, kvt, m);
}

void m5n_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                   cudaStream_t st) {
    cu_launch(k_idx_score, dim3(std::min<unsigned>(blocks(cap, IKT), IKG), blocks(nq, IQB)), IQB * 8, 0, st, q, w, pages, kvt, sc, cap, t0, nq, m);
}

void m5n_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_top, nq, 1024, 0, st, sc, cap, sel, t0, m);
}

void m5n_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, int T, const Meta* m, cudaStream_t st) {
    // key splits: decode-sized steps fill the GPU (T ns <= 256: M5N_PART)
    const int ns = T <= 2 ? NSPLIT : T <= 4 ? 16 : T <= 8 ? 8 : T <= 64 ? 4 : T <= 128 ? 2 : 1;
    cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem));
    cu_launch(k_attn, dim3(1, T, ns), 256, sizeof(AttnMem), st, q, pages, sel, kvt, out, part, m);
    if (ns > 1)
        cu_launch(k_attn_join, T * AH, AD, 0, st, part, out, ns);
}

void m5n_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, cudaStream_t st) {
    cu_launch(k_layernorm, rows, 256, 0, st, x, w, b, y, n, eps);
}

void m5n_layernorm_quant(const float* x, const float* w, const float* b, int8_t* aq, float* as, int rows, int n, float eps,
                         cudaStream_t st) {
    cu_launch(k_layernorm_quant, rows, 256, 0, st, x, w, b, aq, as, n, eps);
}

void m5n_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
               int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_topk<false>, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts, (const int*)nullptr, (int*)nullptr,
              (int*)nullptr);
    cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void m5n_route_mark(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* pos, int* nmiss,
                    cudaStream_t st) {
    cu_launch(k_topk<true>, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts, slot, pos, nmiss);
}

void m5n_moe_plan(const int* ids, const int* slot, int T, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void m5n_relu2(const float* x, float* h, size_t n, float c, cudaStream_t st) {
    cu_launch(k_relu2, blocks(n, 256), 256, 0, st, x, h, n, c);
}

void m5n_relu2_quant(const float* x, int8_t* aq, float* as, size_t n, float c, cudaStream_t st, const int* rn, int r0, int cols) {
    if (n)
        cu_launch(k_relu2_quant, blocks(n, 256), 256, 0, st, x, aq, as, n, c, rn, r0, cols);
}

void m5n_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st) {
    cu_launch(k_moe_gather, blocks((size_t)T * DL, 256), 256, 0, st, yd, pos, wts, yg, T);
}

void m5n_lot_plan(const int* ids, const int* slot, int T, int LA, int nl, int* lcnt, int* gb, int* lng, int* lgs, int* loff, int* rn,
                  int* pos, int* rows, cudaStream_t st) {
    const int nch = (int)blocks(T, M5N_LOT_TOKENS);
    cu_launch(k_lot_count, nch, NE, 0, st, ids, slot, T * MK, lcnt);
    cu_launch(k_lot_plan, 1, NE, 0, st, slot, nch, LA, nl, lcnt, gb, lng, lgs, loff, rn);
    cu_launch(k_lot_place, nch, 32, 0, st, ids, slot, T * MK, lcnt, gb, pos, rows);
}

void m5n_lot_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, int lo, int LA, const int* rn, bool first,
                    cudaStream_t st) {
    cu_launch(k_lot_gather, blocks((size_t)T * DL, 256), 256, 0, st, yd, pos, wts, yg, T, lo, LA, rn, first);
}

void m5n_moe_scatter(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* yg, int nu,
                     cudaStream_t st) {
    cu_launch(k_moe_scatter, nu, 256, 0, st, yd, tok, start, ent, wts, yg);
}

void m5n_latent_norm(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, float* out, int T, cudaStream_t st) {
    cu_launch(k_latent_norm, T, 256, 0, st, yg, yr, nmiss, w, eps, out);
}

void m5n_latent_norm_quant(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, int8_t* aq, float* as, int T,
                           cudaStream_t st) {
    cu_launch(k_latent_norm_quant, T, 256, 0, st, yg, yr, nmiss, w, eps, aq, as);
}

void m5n_embed_q8(const uint8_t* table, const int* ids, int n, float* out, cudaStream_t st) {
    cu_launch(k_embed_q8, n, 256, 0, st, table, ids, out);
}
