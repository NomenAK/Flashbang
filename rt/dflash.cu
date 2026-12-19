// GPU ops of the DFlash2 drafter (rt/dflash_ops.h). A draft pass is about 70 launches: these and the GEMVs.
#include "dflash_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>
#include <climits>

namespace {

using namespace dfl;

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p, float theta) {   // NeoX: dims d and d + HD / 2
    float s, c;
    sincosf((float)p * powf(theta, -2.f * d / HD), &s, &c);
    const float a = x0 * c - x1 * s, b = x1 * c + x0 * s;
    x0 = a;
    x1 = b;
}

// a warp's head of HD (4 values a lane: l + 32 i) RMS-normed with w, then rotated at p
__device__ __forceinline__ void head_norm_rope(float* a, const float* w, float eps, int l, int p, float theta) {
    float ss = 0;
    for (int i = 0; i < 4; i++)
        ss += a[i] * a[i];
    const float f = rsqrtf(warp_sum(ss) / HD + eps);
    for (int i = 0; i < 4; i++)
        a[i] *= f * w[l + 32 * i];
    rope_pair(a[0], a[2], l, p, theta);
    rope_pair(a[1], a[3], l + 32, p, theta);
}

template <class S> __global__ void k_tap(const float4* x, float* taps, int k, int T) {
    constexpr int D = S::D;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D / 4)
        return;

    const size_t t = i / (D / 4), c = i % (D / 4);
    float4 v = x[t * S::TB * (D / 4) + c];
    if constexpr (S::TB > 1) {
        for (int b = 1; b < S::TB; b++) {
            const float4 w = x[(t * S::TB + b) * (D / 4) + c];
            v = make_float4(v.x + w.x, v.y + w.y, v.z + w.z, v.w + w.w);
        }
        constexpr float f = 1.0f / S::TB;
        v = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
    }
    ((float4*)(taps + (t * NT + k) * D))[c] = v;
}

// a block of 2 NKV warps a row and layer: K's heads normed and rotated, V's as they are
template <class S>
__global__ void k_ctx(const float* kv, size_t ls, DfNorms kn, float eps, float theta, __nv_bfloat16* ring, int nring, const Meta* m) {
    constexpr int NKV = S::NKV, KVW = S::KVW;
    const int t = blockIdx.x, layer = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int slot = m->slot[t], p = m->pos[t];
    if (slot >= nring)
        return;

    const float* src = kv + layer * ls + (size_t)t * 2 * KVW + w * HD;   // the first NKV warps: K's heads; the others: V's
    float a[4];
    for (int i = 0; i < 4; i++)
        a[i] = src[l + 32 * i];
    if (w < NKV)
        head_norm_rope(a, kn.w[layer], eps, l, p, theta);
    __nv_bfloat16* dst = ring + (((size_t)slot * NL + layer) * S::RING + p % S::RING) * 2 * KVW + w * HD;
    for (int i = 0; i < 4; i++)
        dst[l + 32 * i] = __float2bfloat16(a[i]);
}

template <class S> __global__ void k_conv(const float* x, const float* dyn, const float* base, int s, float* y, bool add, int n) {
    constexpr int D = S::D, DYN = S::DYN;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * D)
        return;

    const int t = (int)(i / D), c = (int)(i % D), g = c / CG;
    const float* dy = dyn + (size_t)t * DYN + s * (DYN / 2);
    float v = (base[(s * 2) * D + c] + dy[g]) * x[i];
    if (t % BS)
        v += (base[(s * 2 + 1) * D + c] + dy[D / CG + g]) * x[i - D];
    y[i] = add ? y[i] + v : v;
}

// a block of 8 warps a row: warps over its NH q heads, then its NKV k heads
template <class S> __global__ void k_qk(float* qkv, const float* qn, const float* kn, float eps, float theta, const Meta* m) {
    constexpr int NH = S::NH, NKV = S::NKV, QKV = S::QKV;
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, p = m->pos[t];
    for (int h = w; h < NH + NKV; h += 8) {
        float* x = qkv + (size_t)t * QKV + h * HD;
        float a[4];
        for (int i = 0; i < 4; i++)
            a[i] = x[l + 32 * i];
        head_norm_rope(a, h < NH ? qn : kn, eps, l, p, theta);
        for (int i = 0; i < 4; i++)
            x[l + 32 * i] = a[i];
    }
}

// a block of 256 a draft block, 4 q heads (of one KV head) and key split, as rt/ink.cu's k_sattn: its QR rows (block
// row r / 4, head r % 4 of the 4; warp w holds block row w), keys in tiles of SKT staged in shared memory (f16), the
// context's (from the ring) before the block's; scores 4 rows x 1 key a thread, the output 4 rows x 4 dims. The tiles
// split over gridDim.z blocks, 2 tiles a block at least; each split's softmax partials (max, sum, values a row) into
// part, merged by the last block of the (draft block, q heads) to finish: each row's split weights first
constexpr int QR = BS * 4, SKT = 32, KLD = HD + 2, SQ = HD + 4;
static_assert(SPLIT <= 16 && QR * 8 == 256, "the merge: 8 threads a row, two splits each");
__device__ unsigned g_cnt[MSX / BS * 8];   // (up to 32 q heads)
template <class S>
__global__ void __launch_bounds__(256) k_attn(const float* qkv, const __nv_bfloat16* ring, int layer, float* out, const Meta* m, float* part) {
    constexpr int NH = S::NH, QKV = S::QKV, KVW = S::KVW;
    static_assert(S::G % 4 == 0 && NH <= 32, "4 q heads a block, of one KV head");
    __shared__ __align__(16) float sq[QR][SQ];
    __shared__ __align__(16) __half sk[SKT][KLD], sv[SKT][KLD];
    __shared__ float ss[QR][SKT + 1];
    __shared__ float sm[QR], sl[QR], sa[QR];
    __shared__ int slo[BS];
    __shared__ float sf[QR][SPLIT];   // the merge: each split's weight in a row
    const int g = blockIdx.x, y = blockIdx.y, h0 = y * 4, kh = h0 / S::G, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (g >= m->nseg)
        return;

    const int r0 = m->s0[g], P = m->pos[r0];
    const int j0 = max(0, P - (WIN - 1)), nc = P - j0, nk = nc + BS;
    const int nt = (nk + SKT - 1) / SKT, ne = min((int)gridDim.z, (nt + 1) / 2), sp = blockIdx.z;   // tiles, splits used
    if (sp >= ne)
        return;

    const int kb = sp * nt / ne * SKT, ke = min(nk, (sp + 1) * nt / ne * SKT);
    const __nv_bfloat16* rl = ring + ((size_t)m->sslot[g] * NL + layer) * S::RING * 2 * KVW;
    {   // (every load issued before the first store)
        constexpr int NQ = QR * HD / 256;
        float qv[NQ];
#pragma unroll
        for (int k = 0; k < NQ; k++) {
            const int i = tid + 256 * k, r = i / HD, d = i % HD;
            qv[k] = qkv[(size_t)(r0 + r / 4) * QKV + (h0 + r % 4) * HD + d];
        }
#pragma unroll
        for (int k = 0; k < NQ; k++) {
            const int i = tid + 256 * k;
            sq[i / HD][i % HD] = qv[k] * rsqrtf((float)HD);
        }
    }
    for (int i = tid; i < QR; i += 256) {
        sm[i] = -INFINITY;
        sl[i] = 0;
    }
    if (tid < BS)
        slo[tid] = max(0, P + tid - (WIN - 1) - j0);   // block row tid's first context key in the window

    float acc[4][4] = {};
    for (int k0 = kb; k0 < ke; k0 += SKT) {
        __syncthreads();
        {   // a warp a key row (rows w + 8 j), 4 dims a lane; every load issued before the first store
            constexpr int NJ = SKT / 8;
            float4 kf[NJ], vf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const int u = k0 + w + 8 * j;
                kf[j] = vf[j] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (u < nc) {   // the context's, from the ring (bf16)
                    const __nv_bfloat16* kr = rl + (size_t)((j0 + u) % S::RING) * 2 * KVW + kh * HD + 4 * lane;
                    const uint2 a = *(const uint2*)kr, b = *(const uint2*)(kr + KVW);
                    kf[j] = make_float4(__uint_as_float(a.x << 16), __uint_as_float(a.x & 0xffff0000u), __uint_as_float(a.y << 16),
                                        __uint_as_float(a.y & 0xffff0000u));
                    vf[j] = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16),
                                        __uint_as_float(b.y & 0xffff0000u));
                } else if (u < nk) {   // the block's own
                    const float* br = qkv + (size_t)(r0 + u - nc) * QKV + NH * HD + kh * HD + 4 * lane;
                    kf[j] = *(const float4*)br;
                    vf[j] = *(const float4*)(br + KVW);
                }
            }
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                __half2* dk = (__half2*)&sk[w + 8 * j][4 * lane];
                __half2* dv = (__half2*)&sv[w + 8 * j][4 * lane];
                dk[0] = __floats2half2_rn(kf[j].x, kf[j].y);
                dk[1] = __floats2half2_rn(kf[j].z, kf[j].w);
                dv[0] = __floats2half2_rn(vf[j].x, vf[j].y);
                dv[1] = __floats2half2_rn(vf[j].z, vf[j].w);
            }
        }
        __syncthreads();

        {
            float sc[4] = {};
            for (int e = 0; e < HD; e += 2) {
                const float2 kf = __half22float2(*(const __half2*)&sk[lane][e]);
                for (int i = 0; i < 4; i++) {
                    const float2 qv = *(const float2*)&sq[4 * w + i][e];
                    sc[i] += qv.x * kf.x + qv.y * kf.y;
                }
            }
            const int u = k0 + lane;
            const bool ok = u < nk && (u < nc ? u >= slo[w] : !S::CAUSAL || u - nc <= w);
            for (int i = 0; i < 4; i++)
                ss[4 * w + i][lane] = ok ? sc[i] : -INFINITY;
        }
        __syncthreads();

        for (int row = w; row < QR; row += 8) {   // the online softmax: a warp a row, a key a lane
            const float v0 = ss[row][lane];
            float tm = v0;
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float m2 = fmaxf(sm[row], tm), p0 = v0 == -INFINITY ? 0.f : expf(v0 - m2);
            const float ps = warp_sum(p0);
            ss[row][lane] = p0;
            if (!lane) {
                sa[row] = m2 == -INFINITY ? 1.f : expf(sm[row] - m2);
                sl[row] = sl[row] * sa[row] + ps;
                sm[row] = m2;
            }
        }
        __syncthreads();

        for (int i = 0; i < 4; i++)
            for (int u = 0; u < 4; u++)
                acc[i][u] *= sa[4 * w + i];
        const int kn = min(SKT, nk - k0);
        for (int kk = 0; kk < kn; kk++) {
            const float2 va = __half22float2(*(const __half2*)&sv[kk][4 * lane]), vb = __half22float2(*(const __half2*)&sv[kk][4 * lane + 2]);
            for (int i = 0; i < 4; i++) {
                const float pv = ss[4 * w + i][kk];
                acc[i][0] += pv * va.x;
                acc[i][1] += pv * va.y;
                acc[i][2] += pv * vb.x;
                acc[i][3] += pv * vb.y;
            }
        }
    }

    __syncthreads();
    if (ne == 1) {
        for (int i = 0; i < 4; i++)
            for (int u = 0; u < 4; u++)
                out[(size_t)(r0 + w) * NH * HD + (h0 + i) * HD + 4 * lane + u] = acc[i][u] / sl[4 * w + i];
        return;
    }

    float* pb = part + (size_t)(g * gridDim.y + y) * gridDim.z * QR * (HD + 2);   // this (draft block, q heads)'s partials
    float* pp = pb + (size_t)sp * QR * (HD + 2);
    for (int i = 0; i < 4; i++)
        for (int u = 0; u < 4; u++)
            pp[(4 * w + i) * (HD + 2) + 2 + 4 * lane + u] = acc[i][u];
    for (int row = tid; row < QR; row += 256) {
        pp[row * (HD + 2)] = sm[row];
        pp[row * (HD + 2) + 1] = sl[row];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (!tid) {
        last = atomicAdd(&g_cnt[g * gridDim.y + y], 1u) == (unsigned)ne - 1;
        if (last)
            g_cnt[g * gridDim.y + y] = 0;
    }
    __syncthreads();
    if (!last)
        return;

    {   // 8 threads a row: its splits' maxima and sums (SPLIT <= 16: two splits a thread)
        const int row = tid / 8, j = tid % 8;
        float mx[2], l[2], M = -INFINITY, L = 0;
        for (int u = 0; u < 2; u++) {
            const float* x = pb + ((size_t)(j + 8 * u) * QR + row) * (HD + 2);
            mx[u] = j + 8 * u < ne ? __ldcg(x) : -INFINITY;
            l[u] = j + 8 * u < ne ? __ldcg(x + 1) : 0.f;
            M = fmaxf(M, mx[u]);
        }
        for (int o = 4; o; o >>= 1)
            M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float f[2];
        for (int u = 0; u < 2; u++) {
            f[u] = mx[u] == -INFINITY ? 0.f : expf(mx[u] - M);
            L += l[u] * f[u];
        }
        for (int o = 4; o; o >>= 1)
            L += __shfl_xor_sync(0xffffffffu, L, o);
        for (int u = 0; u < 2; u++)
            if (j + 8 * u < ne)
                sf[row][j + 8 * u] = f[u] / L;
    }
    __syncthreads();
    constexpr int NO = QR * HD / 256;   // outputs a thread
    float A[NO] = {};
    for (int s = 0; s < ne; s++) {
        const float* x = pb + (size_t)s * QR * (HD + 2) + 2;
#pragma unroll
        for (int k = 0; k < NO; k++) {
            const int i = tid + 256 * k, row = i / HD, e = i % HD;
            A[k] += __ldcg(x + (size_t)row * (HD + 2) + e) * sf[row][s];
        }
    }
#pragma unroll
    for (int k = 0; k < NO; k++) {
        const int i = tid + 256 * k, row = i / HD, e = i % HD;
        out[(size_t)(r0 + row / 4) * NH * HD + (h0 + row % 4) * HD + e] = A[k];
    }
}

template <class S> __global__ void k_swiglu(const float* gu, float* h, int n) {
    constexpr int FF = S::FF;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * FF)
        return;

    const size_t t = i / FF, j = i % FF;
    const float gv = gu[t * 2 * FF + j];
    h[i] = gv * sigm(gv) * gu[t * 2 * FF + FF + j];
}

// (value, token) a is better than b: the higher value, then the lower token
__device__ __forceinline__ bool better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

// a block of 256 a draft block, its positions in turn: the TOPK candidates best first (each round the best below the
// last one picked), the bilinear scores of the token before against them (warp w: candidates w, w + 8), the argmax
__global__ void __launch_bounds__(256) k_walk(const float* cval, const int* cidx, const int* ccnt, int ccap, const float* gate,
                                              const __nv_bfloat16* prev, const __nv_bfloat16* next, int* did, float* conf, int ndm) {
    __shared__ float sv[TOPK], sag[RANK], ssc[TOPK], wv[8];
    __shared__ int si[TOPK], wi[8];
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int i = 1; i < BS; i++) {
        const int r = g * (BS - 1) + i - 1, n = min(ccnt[r], ccap);
        const float* v = cval + (size_t)r * ccap;
        const int* id = cidx + (size_t)r * ccap;
        float pv = INFINITY;
        int pt = -1;
        for (int k = 0; k < TOPK; k++) {
            float bv = -INFINITY;
            int bi = INT_MAX;
            for (int j = tid; j < n; j += 256) {
                const float x = fmaxf(v[j], -FLT_MAX);   // (NaN ranks lowest)
                const int t = id[j];
                if (better(x, t, pv, pt) || (x == pv && t == pt))
                    continue;   // already picked
                if (better(x, t, bv, bi)) {
                    bv = x;
                    bi = t;
                }
            }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (!lane) {
                wv[w] = bv;
                wi[w] = bi;
            }
            __syncthreads();
            if (!tid) {
                for (int u = 1; u < 8; u++)
                    if (better(wv[u], wi[u], wv[0], wi[0])) {
                        wv[0] = wv[u];
                        wi[0] = wi[u];
                    }
                sv[k] = wi[0] == INT_MAX ? -INFINITY : wv[0];   // (fewer candidates than TOPK: none)
                si[k] = wi[0] == INT_MAX ? (k ? si[0] : 0) : wi[0];
            }
            __syncthreads();
            pv = sv[k];
            pt = si[k];
            __syncthreads();
        }

        const int pred = did[(i - 1) * ndm + g];
        for (int q = tid; q < RANK; q += 256)
            sag[q] = __bfloat162float(prev[(size_t)pred * RANK + q]) * gate[(size_t)r * RANK + q];
        __syncthreads();
        for (int c = w; c < TOPK; c += 8) {
            const __nv_bfloat16* b = next + (size_t)si[c] * RANK;
            float a = 0;
            for (int q = lane; q < RANK; q += 32)
                a += sag[q] * __bfloat162float(b[q]);
            a = warp_sum(a);
            if (!lane)
                ssc[c] = sv[c] + a;
        }
        __syncthreads();
        if (!tid) {
            int j = 0;
            for (int c = 1; c < TOPK; c++)
                if (ssc[c] > ssc[j])
                    j = c;
            float z = 0;
            for (int c = 0; c < TOPK; c++)
                z += expf(ssc[c] - ssc[j]);
            did[i * ndm + g] = si[j];
            conf[i * ndm + g] = 1.f / z;
        }
        __syncthreads();
    }
}

}   // namespace

template <class S> void df_tap(const float* x, float* taps, int k, int T, cudaStream_t st) {
    cu_launch(k_tap<S>, blocks((size_t)T * S::D / 4, 256), 256, 0, st, (const float4*)x, taps, k, T);
}

template <class S>
void df_ctx(const float* kv, size_t lstride, DfNorms kn, float eps, float theta, void* ring, int nring, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_ctx<S>, dim3(T, NL), 32 * 2 * S::NKV, 0, st, kv, lstride, kn, eps, theta, (__nv_bfloat16*)ring, nring, m);
}

template <class S> void df_conv(const float* x, const float* dyn, const float* base, int s, float* y, bool add, int n, cudaStream_t st) {
    cu_launch(k_conv<S>, blocks((size_t)n * S::D, 256), 256, 0, st, x, dyn, base, s, y, add, n);
}

template <class S> void df_qk(float* qkv, const float* qn, const float* kn, float eps, float theta, int n, const Meta* m, cudaStream_t st) {
    cu_launch(k_qk<S>, n, 256, 0, st, qkv, qn, kn, eps, theta, m);
}

template <class S> void df_attn(const float* qkv, const void* ring, int layer, float* o, int nd, const Meta* m, float* part, cudaStream_t st) {
    cu_launch(k_attn<S>, dim3(nd, S::NH / 4, std::max(1, SPLIT / nd)), 256, 0, st, qkv, (const __nv_bfloat16*)ring, layer, o, m, part);
}

template <class S> void df_swiglu(const float* gu, float* h, int n, cudaStream_t st) {
    cu_launch(k_swiglu<S>, blocks((size_t)n * S::FF, 256), 256, 0, st, gu, h, n);
}

#define DF_OPS(S)                                                                                                                  \
    template void df_tap<S>(const float*, float*, int, int, cudaStream_t);                                                         \
    template void df_ctx<S>(const float*, size_t, DfNorms, float, float, void*, int, int, const Meta*, cudaStream_t);              \
    template void df_conv<S>(const float*, const float*, const float*, int, float*, bool, int, cudaStream_t);                      \
    template void df_qk<S>(float*, const float*, const float*, float, float, int, const Meta*, cudaStream_t);                      \
    template void df_attn<S>(const float*, const void*, int, float*, int, const Meta*, float*, cudaStream_t);                      \
    template void df_swiglu<S>(const float*, float*, int, cudaStream_t);
DF_OPS(Flash)
DF_OPS(A3B)
DF_OPS(D27)
DF_OPS(Mg)
DF_OPS(Glm)

void df_walk(const float* cval, const int* cidx, const int* ccnt, int ccap, const float* gate, const void* prev, const void* next, int* did,
             float* conf, int ndm, int nd, cudaStream_t st) {
    cu_launch(k_walk, nd, 256, 0, st, cval, cidx, ccnt, ccap, gate, (const __nv_bfloat16*)prev, (const __nv_bfloat16*)next, did, conf, ndm);
}
