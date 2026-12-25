// GPU ops of Hy4.1 Flash (rt/hy_ops.h). Straightforward kernels, several of them GLM's (rt/glm.cu) in this model's shape.
#include "hy_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

constexpr int D = 3072, NB = 4, MIX = 8;               // stream width, streams, coefficients a sublayer
constexpr int AD = 512, RD = 64, AK = AD + RD;         // latent, rotary dims, a stored row
constexpr int IH = 16, ID = 128, POOL = 4, ITOP = 511; // indexer heads, size; positions a pool, earlier pools a query keeps
constexpr int WIN = 512, RING = HY_RING;
constexpr int NE = 512, MK = 16, FF = 1536, DL = 1536; // experts, experts a token, expert FFN width, latent
constexpr int NGH = 16, ED = 96;                       // Engram rows a token, their width
constexpr size_t PE = HY_PAGE, OP_ = (size_t)KP * AK;  // a layer's page, its pooled keys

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

__device__ __forceinline__ float ldk(const void* p, size_t i, int t) {
    if (t == KV_F16)
        return __half2float(((const __half*)p)[i]);
    if (t == KV_BF16)
        return __bfloat162float(((const __nv_bfloat16*)p)[i]);
    return ((const float*)p)[i];
}

__device__ __forceinline__ void stk(void* p, size_t i, int t, float v) {
    if (t == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (t == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else
        ((float*)p)[i] = v;
}

// ---- hyper-connections

__global__ void __launch_bounds__(1024) k_hc_in(const float* raw, const float* R, const float* sc, const float* b, const float* w, float eps,
                                                float heps, float mag, int post, float* mix, float* out) {
    __shared__ float pre[NB];
    constexpr int DT = D / 1024;
    const int t = blockIdx.x, i = threadIdx.x;
    const float* r = R + (size_t)t * NB * D;
    float v[NB][DT], ss = 0;
#pragma unroll
    for (int j = 0; j < NB; j++)
#pragma unroll
        for (int k = 0; k < DT; k++) {
            v[j][k] = r[j * D + i + k * 1024];
            ss += v[j][k] * v[j][k];
        }

    const float rs = rsqrtf(block_sum(ss) / (NB * D) + eps);
    if (i < (post ? MIX : NB)) {
        const float x = raw[(size_t)t * (post ? MIX : NB) + i] * rs;
        if (i < NB)
            pre[i] = sigm(x * sc[0] + b[i]) + heps;
        else
            mix[(size_t)t * MIX + i] = mag * sigm(x * sc[1] + b[i]) + heps;
        if (post && i < NB)
            mix[(size_t)t * MIX + i] = pre[i];
    }

    __syncthreads();
    float y[DT];
    ss = 0;
#pragma unroll
    for (int k = 0; k < DT; k++) {
        y[k] = pre[0] * v[0][k] + pre[1] * v[1][k] + pre[2] * v[2][k] + pre[3] * v[3][k];
        ss += y[k] * y[k];
    }

    const float ys = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < DT; k++)
        out[(size_t)t * D + i + k * 1024] = y[k] * ys * w[i + k * 1024];
}

__global__ void k_hc_post(float* R, const float* y, const float* ys, const float* mix, const float* w, float eps) {
    constexpr int DT = D / 256;
    const int t = blockIdx.x, i = threadIdx.x;
    float v[DT], ss = 0;
#pragma unroll
    for (int k = 0; k < DT; k++) {
        const size_t e = (size_t)t * D + i + k * 256;
        v[k] = y[e] + (ys ? ys[e] : 0.f);
        ss += v[k] * v[k];
    }

    const float rs = rsqrtf(block_sum(ss) / D + eps);
    float* r = R + (size_t)t * NB * D;
    const float* p = mix + (size_t)t * MIX + NB;
#pragma unroll
    for (int k = 0; k < DT; k++) {
        const int d = i + k * 256;
        const float x = v[k] * rs * w[d];
#pragma unroll
        for (int c = 0; c < NB; c++)
            r[c * D + d] += p[c] * x;
    }
}

// ---- attention

// the axis of rotary pair i: 0 (t), 1 (row), 2 (col); sections 12, 10, 10 interleaved
__host__ __device__ __forceinline__ int axis(int i) {
    return i < 30 ? i % 3 : 0;
}

__global__ void k_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, int r0) {
    const size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int i = (int)(n % (RD / 2)), h = (int)(n / (RD / 2) % heads), t = (int)(n / (RD / 2) / heads);
    if (t >= T)
        return;

    float* p = x + (size_t)t * ld + (size_t)h * hd + hd - RD + 2 * i;
    float s, c;
    sincosf(m->rp[t + r0][axis(i)] * fr[i], &s, &c);
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = b * c + a * s;
}

// per (head, 32 rows): each thread holds K / 8 of a row's weights; per token x in shared memory, 8 lanes a row
template <int K> __global__ void __launch_bounds__(256) k_headmm(const __nv_bfloat16* W, const float* x, int xh, float* y, int yh, int H,
                                                                 int N, int T) {
    __shared__ float xs[K];
    const int h = blockIdx.x, r = threadIdx.x >> 3, ks = threadIdx.x & 7, n = blockIdx.y * 32 + r;
    float w[K / 8];
    const __nv_bfloat16* wr = W + ((size_t)h * N + n) * K;
#pragma unroll
    for (int i = 0; i < K / 8; i++)
        w[i] = __bfloat162float(wr[i * 8 + ks]);
    for (int t = 0; t < T; t++) {
        __syncthreads();
        for (int i = threadIdx.x; i < K; i += 256)
            xs[i] = x[((size_t)t * H + h) * xh + i];
        __syncthreads();
        float a = 0;
#pragma unroll
        for (int i = 0; i < K / 8; i++)
            a += w[i] * xs[i * 8 + ks];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        if (!ks)
            y[((size_t)t * H + h) * yh + n] = a;
    }
}

__global__ void k_q_rot(const float* q, float* qa, size_t rows) {
    const size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x, r = n / RD, d = n % RD;
    if (r < rows)
        qa[r * AK + AD + d] = q[r * 256 + 192 + d];
}

// position p's page (element offset) in segment s's table
__device__ __forceinline__ size_t page_of(const Meta* m, int s, int p) {
    return (size_t)m->page[m->poff[s] + p / KP] * PE;
}

__global__ void k_ring_put(const float* x, int n, void* ring, size_t sstride, int kvt, const Meta* m, int r0) {
    const int t = blockIdx.x;
    const size_t base = (size_t)m->slot[t + r0] * sstride + (size_t)(m->pos[t + r0] % RING) * n;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
        stk(ring, base + d, kvt, x[(size_t)t * n + d]);
}

__global__ void k_pos_put(int* rpr, int T, const Meta* m, int r0) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T)
        for (int a = 0; a < 3; a++)
            rpr[((size_t)m->slot[t + r0] * RING + m->pos[t + r0] % RING) * 3 + a] = m->rp[t + r0][a];
}

__global__ void k_kv_put(const float* kv, void* pages, int kvt, const Meta* m, int r0) {
    const int t = blockIdx.x, p = m->pos[t + r0];
    const size_t base = page_of(m, m->tseg[t + r0], p) + (size_t)(p % KP) * AK;
    for (int d = threadIdx.x; d < AK; d += blockDim.x)
        stk(pages, base + d, kvt, kv[(size_t)t * AK + d]);
}

__global__ void k_pool(const void* ring, size_t sstride, const int* rpr, const float* ape, const float* w, float eps, const float* fr,
                       void* pages, int kvt, const Meta* m, int r0) {
    __shared__ float y[ID];
    const int t = blockIdx.x, p = m->pos[t + r0], d = threadIdx.x;
    if (p % POOL != POOL - 1)
        return;

    const int p0 = p - (POOL - 1);
    const size_t base = (size_t)m->slot[t + r0] * sstride;
    float lg[POOL], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < POOL; i++)
        mx = fmaxf(mx, lg[i] = ldk(ring, base + (size_t)(RING + (p0 + i) % RING) * ID + d, kvt) + ape[i * ID + d]);
    float s = 0, a = 0;
#pragma unroll
    for (int i = 0; i < POOL; i++) {
        const float e = expf(lg[i] - mx);
        s += e;
        a += e * ldk(ring, base + (size_t)((p0 + i) % RING) * ID + d, kvt);
    }

    a /= s;
    y[d] = a * rsqrtf(block_sum(a * a) / ID + eps) * w[d];
    __syncthreads();
    float v = y[d];
    if (d >= ID - RD) {
        const int i = (d - (ID - RD)) / 2;
        float sn, cs;
        sincosf(rpr[((size_t)m->slot[t + r0] * RING + p0 % RING) * 3 + axis(i)] * fr[i], &sn, &cs);
        v = d & 1 ? y[d] * cs + y[d - 1] * sn : y[d] * cs - y[d + 1] * sn;
    }

    stk(pages, page_of(m, m->tseg[t + r0], p) + OP_ + (size_t)(p % KP / POOL) * ID + d, kvt, v);
}

constexpr int IT = 32;   // pools a scoring block

__global__ void __launch_bounds__(256) k_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0,
                                                   const Meta* m, int r0) {
    __shared__ float qs[IH][ID];
    __shared__ float ks[IT][ID + 1];
    __shared__ float red[8][IT];
    const int qi = blockIdx.y, t = t0 + qi, j0 = blockIdx.x * IT;
    const int vis = m->pos[t + r0] / POOL, s = m->tseg[t + r0];
    if (vis <= ITOP || j0 >= vis)
        return;

    for (int i = threadIdx.x; i < IH * ID; i += 256)
        qs[i / ID][i % ID] = q[(size_t)t * IH * ID + i];
    for (int i = threadIdx.x; i < IT * ID; i += 256) {
        const int k = i / ID, d = i % ID, j = j0 + k;
        ks[k][d] = j < vis ? ldk(pages, page_of(m, s, j * POOL) + OP_ + (size_t)(j % (KP / POOL)) * ID + d, kvt) : 0.f;
    }

    __syncthreads();
    const int k = threadIdx.x % IT, hg = threadIdx.x / IT;   // pool, a pair of heads
    float acc = 0;
#pragma unroll
    for (int hh = 0; hh < IH / 8; hh++) {
        const int h = hg * (IH / 8) + hh;
        float dot = 0;
#pragma unroll 8
        for (int d = 0; d < ID; d++)
            dot += qs[h][d] * ks[k][d];
        acc += fmaxf(dot, 0.f) * w[(size_t)t * IH + h];
    }

    red[hg][k] = acc * 0.022097087f;   // 1 / sqrt(IH ID)
    __syncthreads();
    if (threadIdx.x < IT) {
        const int j = j0 + threadIdx.x;
        float v = 0;
        for (int g = 0; g < 8; g++)
            v += red[g][threadIdx.x];
        if (j < vis)
            sc[(size_t)qi * cap + j] = v;
    }
}

__device__ __forceinline__ uint32_t okey(float f) {   // order-preserving
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// over the threads' bins (hist, n bins): the bin b with at least need values at or above it and fewer above; *above: the
// values above it
__device__ int find_bin(const uint32_t* hist, int n, int need, int* above) {
    __shared__ int res[2];
    const int per = (n + blockDim.x - 1) / blockDim.x, b0 = n - (threadIdx.x + 1) * per;   // thread 0: the top bins
    int c = 0;
    for (int b = b0; b < b0 + per; b++)
        if (b >= 0)
            c += hist[b];
    int tot;
    const int before = block_scan(c, &tot);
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

// the ITOP-th largest score by a radix search over its key's bits, then the kept pools in ascending order (ties: the lower)
__global__ void __launch_bounds__(1024) k_idx_top(const float* sc, int cap, int* sel, int t0, const Meta* m, int r0) {
    __shared__ uint32_t hist[4096];
    const int qi = blockIdx.x, t = t0 + qi, n = m->pos[t + r0] / POOL;
    if (n <= ITOP)
        return;

    const float* x = sc + (size_t)qi * cap;
    int need = ITOP, above;
    uint32_t thr = 0;
    const int shifts[3] = { 20, 8, 0 }, bits[3] = { 12, 12, 8 };
    for (int lv = 0; lv < 3; lv++) {
        const int nb = 1 << bits[lv];
        for (int i = threadIdx.x; i < nb; i += blockDim.x)
            hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t k = okey(x[i]);
            if (lv == 0 || (k >> (shifts[lv] + bits[lv])) == thr)
                atomicAdd(&hist[(k >> shifts[lv]) & (nb - 1)], 1u);
        }

        __syncthreads();
        const int b = find_bin(hist, nb, need, &above);
        need -= above;
        thr = thr << bits[lv] | (uint32_t)b;
    }

    int* o = sel + (size_t)t * ITOP;
    const int per = (n + blockDim.x - 1) / blockDim.x, i0 = threadIdx.x * per, i1 = min(n, i0 + per);
    int gt = 0, eq = 0;
    for (int i = i0; i < i1; i++) {
        const uint32_t k = okey(x[i]);
        gt += k > thr;
        eq += k == thr;
    }

    int tg, te;
    int gb = block_scan(gt, &tg), eb = block_scan(eq, &te);
    for (int i = i0; i < i1; i++) {
        const uint32_t k = okey(x[i]);
        if (k > thr) {
            o[gb + min(eb, need)] = i;
            gb++;
        } else if (k == thr) {
            if (eb < need)
                o[gb + eb] = i;
            eb++;
        }
    }
}

// Attention on the tensor cores, as rt/glm.cu's k_attn: a block per (token, 32 heads, split of the keys), 32 keys a tile; a warp
// owns 64 of the 576 dims in q.K and, but the last warp (the rotary dims), in P V; four heads in the softmax between
constexpr int AB = 32, AT = 32, AW = 64, KW = AK / AW, VW = AD / AW;   // heads a block, keys a tile, dims a warp, warps
struct AttnMem {
    __half k[AT][AK];
    float s[KW][AB][AT];   // the warps' parts of the scores
    __half p[AB][AT];
    float f[AB];           // what the tile's new maximum leaves of the sums so far
};

// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major): f16 in, f32 sums
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *(const uint32_t*)&h;
}

__global__ void __launch_bounds__(KW * 32) k_attn(const float* q, int H, const void* ring, size_t sstride, const void* pages, const int* sel,
                                                  int kvt, const float* sink, float* out, float* part, const Meta* m, int r0, const float* dk) {
    extern __shared__ char smem[];
    AttnMem& M = *(AttnMem*)smem;
    constexpr int G = AB / 16;   // the block's groups of 16 heads: the tensor cores' rows
    const int t = blockIdx.y, h0 = blockIdx.x * AB, ns = gridDim.z, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int r = lane >> 2, c = 2 * (lane & 3), d0 = w * AW;   // a fragment's row (and row + 8), its pair of columns
    const int di = dk ? t % HY_DS : -1;   // a draft row's place in its segment: it sees what the token before the segment does
    const int p = m->pos[t + r0] - di - 1, s = m->tseg[t + r0], own = p / POOL;
    const bool dense = ring || own <= ITOP;
    const int first = ring ? max(0, p - WIN + 1) : 0;
    const int nc = dense ? p + 1 - first : ITOP * POOL + p % POOL + 1, nk = nc + di + 1;   // cached keys, and the segment's own
    const int k0 = (int)((int64_t)nk * blockIdx.z / ns), k1 = (int)((int64_t)nk * (blockIdx.z + 1) / ns);
    const int* st = sel + (size_t)(dk ? m->s0[s] : t) * ITOP;
    const void* src = ring ? ring : pages;

    uint32_t qa[G][AW / 16][4];
    const float* qh = q + ((size_t)t * H + h0) * AK + d0 + c;
    auto q2 = [qh](int h, int d) {
        const __half2 v = __floats2half2_rn(qh[h * AK + d] * (1.f / 16), qh[h * AK + d + 1] * (1.f / 16));   // 1 / sqrt(256)
        return *(const uint32_t*)&v;
    };
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int k = 0; k < AW / 16; k++) {
            qa[g][k][0] = q2(g * 16 + r, k * 16);
            qa[g][k][1] = q2(g * 16 + r + 8, k * 16);
            qa[g][k][2] = q2(g * 16 + r, k * 16 + 8);
            qa[g][k][3] = q2(g * 16 + r + 8, k * 16 + 8);
        }

    float acc[G][AW / 8][4] = {}, mx[AB / VW], l[AB / VW] = {};
#pragma unroll
    for (int j = 0; j < AB / VW; j++)
        mx[j] = -1e30f;

    for (int kb = k0; kb < k1; kb += AT) {
        const int nt = min(AT, k1 - kb);
        __syncthreads();
        for (int j = i; j < AT * (AK / 8); j += blockDim.x) {   // 8 dims of a key at a time
            const int kk = j / (AK / 8), d = j % (AK / 8) * 8;
            uint4* o = (uint4*)&M.k[kk][d];
            if (kk >= nt) {
                *o = make_uint4(0, 0, 0, 0);
                continue;
            }

            const int x = kb + kk;
            if (x >= nc) {
                const float* f = dk + (size_t)(t - di + x - nc) * AK + d;
#pragma unroll
                for (int e = 0; e < 8; e++)
                    M.k[kk][d + e] = __float2half(f[e]);
                continue;
            }

            const int pk = dense ? first + x : x < ITOP * POOL ? st[x / POOL] * POOL + x % POOL : own * POOL + x - ITOP * POOL;
            const size_t off = ring ? (size_t)m->slot[t + r0] * sstride + (size_t)(pk % RING) * AK + d
                                    : page_of(m, s, pk) + (size_t)(pk % KP) * AK + d;
            if (kvt == KV_F16)
                *o = *(const uint4*)((const __half*)src + off);
            else
#pragma unroll
                for (int e = 0; e < 8; e++)
                    M.k[kk][d + e] = __float2half(ldk(src, off + e, kvt));
        }

        __syncthreads();
#pragma unroll
        for (int kg = 0; kg < AT / 8; kg++) {   // q.K
            float v[G][4] = {};
            const __half* kr = &M.k[kg * 8 + r][d0 + c];
#pragma unroll
            for (int k = 0; k < AW / 16; k++) {
                const uint32_t kv[2] = { *(const uint32_t*)(kr + k * 16), *(const uint32_t*)(kr + k * 16 + 8) };
#pragma unroll
                for (int g = 0; g < G; g++)
                    mma(v[g], qa[g][k], kv);
            }

#pragma unroll
            for (int g = 0; g < G; g++) {
                float *a = &M.s[w][g * 16 + r][kg * 8 + c], *b = &M.s[w][g * 16 + r + 8][kg * 8 + c];
                a[0] = v[g][0], a[1] = v[g][1], b[0] = v[g][2], b[1] = v[g][3];
            }
        }

        __syncthreads();
        if (w < VW)
#pragma unroll
            for (int j = 0; j < AB / VW; j++) {   // the softmax under a running maximum
                const int h = w * (AB / VW) + j;
                float v = 0;
#pragma unroll
                for (int x = 0; x < KW; x++)
                    v += M.s[x][h][lane];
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

        __syncthreads();
        if (w >= VW)
            continue;

        uint32_t pa[G][AT / 16][4];
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float f0 = M.f[g * 16 + r], f1 = M.f[g * 16 + r + 8];
#pragma unroll
            for (int n = 0; n < AW / 8; n++)
                acc[g][n][0] *= f0, acc[g][n][1] *= f0, acc[g][n][2] *= f1, acc[g][n][3] *= f1;
#pragma unroll
            for (int k = 0; k < AT / 16; k++) {
                pa[g][k][0] = *(const uint32_t*)&M.p[g * 16 + r][k * 16 + c];
                pa[g][k][1] = *(const uint32_t*)&M.p[g * 16 + r + 8][k * 16 + c];
                pa[g][k][2] = *(const uint32_t*)&M.p[g * 16 + r][k * 16 + 8 + c];
                pa[g][k][3] = *(const uint32_t*)&M.p[g * 16 + r + 8][k * 16 + 8 + c];
            }
        }
#pragma unroll
        for (int k = 0; k < AT / 16; k++)   // P V
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                const int d = d0 + n * 8 + r, x = k * 16 + c;
                const uint32_t kv[2] = { h2(M.k[x][d], M.k[x + 1][d]), h2(M.k[x + 8][d], M.k[x + 9][d]) };
#pragma unroll
                for (int g = 0; g < G; g++)
                    mma(acc[g][n], pa[g][k], kv);
            }
    }

    // rows of 512 sums over their weights' sum and the sink's, or (split keys) the partial sums, their maximum and weight for
    // k_attn_join
    __syncthreads();
    if (w < VW && lane < AB / VW) {
        const int h = h0 + w * (AB / VW) + lane;
        if (ns == 1) {
            const float tm = fmaxf(mx[lane], sink[h]), f = expf(mx[lane] - tm);
            M.f[h - h0] = f / (l[lane] * f + expf(sink[h] - tm));
        } else {
            float* pp = part + (((size_t)t * H + h) * ns + blockIdx.z) * (AD + 2);
            pp[AD] = mx[lane];
            pp[AD + 1] = l[lane];
        }
    }

    __syncthreads();
    if (w >= VW)
        return;

#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int x = 0; x < 2; x++) {
            const int h = g * 16 + r + 8 * x;
            const float f = ns == 1 ? M.f[h] : 1.f;
            float* o = ns == 1 ? out + ((size_t)t * H + h0 + h) * AD : part + (((size_t)t * H + h0 + h) * ns + blockIdx.z) * (AD + 2);
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                o[d0 + n * 8 + c] = acc[g][n][2 * x] * f;
                o[d0 + n * 8 + c + 1] = acc[g][n][2 * x + 1] * f;
            }
        }
}

__global__ void k_attn_join(const float* part, const float* sink, int H, float* out, int ns) {
    const int th = blockIdx.x;   // token * H + head
    const float* pp = part + (size_t)th * ns * (AD + 2);
    const float sk = sink[th % H];
    float M = sk;
    for (int z = 0; z < ns; z++)
        M = fmaxf(M, pp[z * (AD + 2) + AD]);
    float L = expf(sk - M);
    for (int z = 0; z < ns; z++)
        L += pp[z * (AD + 2) + AD + 1] * expf(pp[z * (AD + 2) + AD] - M);
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0;
        for (int z = 0; z < ns; z++)
            a += pp[z * (AD + 2) + d] * expf(pp[z * (AD + 2) + AD] - M);
        out[(size_t)th * AD + d] = a / L;
    }
}

__global__ void k_gate(float* x, const float* g, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        x[i] *= sigm(g[i]);
}

// ---- Engram

__global__ void k_engram_rows(float* e, const float* w, float eps) {   // a row a block, its values three a lane
    float* r = e + (size_t)blockIdx.x * ED;
    const float* wr = w + (size_t)(blockIdx.x % NGH) * ED;
    const int i = threadIdx.x;
    float ss = 0;
#pragma unroll
    for (int k = 0; k < 3; k++)
        ss += r[i + k * 32] * r[i + k * 32];
    const float rs = rsqrtf(warp_sum(ss) / ED + eps);
#pragma unroll
    for (int k = 0; k < 3; k++)
        r[i + k * 32] *= rs * wr[i + k * 32];
}

__global__ void k_engram(float* R, const float* e, const float* kv, const float* b, const float* g, const float* gamma, const float* hs,
                         float eps) {
    const int t = blockIdx.x;
    float any = 0;
    for (int i = threadIdx.x; i < NGH * ED; i += blockDim.x)
        any += fabsf(e[(size_t)t * NGH * ED + i]);
    if (block_sum(any) == 0)
        return;   // an image token

    float* r = R + (size_t)t * NB * D;
    const float* key = kv + (size_t)t * (NB + 1) * D;
    float gate[NB], vs = 0;
#pragma unroll
    for (int c = 0; c < NB; c++) {
        float xx = 0, kk = 0, xk = 0;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float x = r[c * D + i], k = key[c * D + i] + b[c * D + i];
            xx += x * x;
            kk += k * k;
            xk += x * k * g[c * D + i];
        }

        xx = block_sum(xx);
        kk = block_sum(kk);
        const float dot = block_sum(xk) * rsqrtf(xx / D + eps) * rsqrtf(kk / D + eps) * rsqrtf((float)D);
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        gate[c] = sigm(dot < 0 ? -mag : mag);
    }

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = key[NB * D + i] + b[NB * D + i];
        vs += v * v;
    }

    const float rs = rsqrtf(block_sum(vs) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (key[NB * D + i] + b[NB * D + i]) * rs * gamma[i];
#pragma unroll
        for (int c = 0; c < NB; c++)
            r[c * D + i] += v * (gate[c] + hs[c * D + i]);
    }
}

// ---- MoE

__global__ void k_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float s[NE / 32], v[NE / 32];
    for (int j = 0; j < NE / 32; j++) {
        const int e = j * 32 + lane;
        s[j] = sigm(lg[(size_t)t * NE + e]);
        v[j] = rankable(s[j] + b[e]);
    }

    float top[MK];
    int ix[MK];
    for (int k = 0; k < MK; k++) {
        float bvv = -INFINITY, bs = 0;
        int bi = 1 << 30;
        for (int j = 0; j < NE / 32; j++)
            if (v[j] > bvv) {
                bvv = v[j];
                bs = s[j];
                bi = j * 32 + lane;
            }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bvv, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bvv || (ov == bvv && oi < bi)) {
                bvv = ov;
                bs = os;
                bi = oi;
            }
        }

        top[k] = bs;
        ix[k] = bi;
        if ((bi & 31) == lane)
            v[bi >> 5] = -INFINITY;
    }

    if (!lane) {
        float sum = 0;
        for (int k = 0; k < MK; k++)
            sum += top[k];
        for (int k = 0; k < MK; k++) {
            ids[t * MK + k] = ix[k];
            wts[t * MK + k] = top[k] / (sum + 1e-20f) * scale;
        }
    }
}

// as rt/ops.cu's moe_plan: one block of NE threads, groups of resident experts (ascending id), their rows, pos per assignment
__global__ void k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        if (slot[ids[i]] >= 0)
            atomicAdd(&cnt[ids[i]], 1);
        else
            atomicAdd(&miss, 1);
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

    const int ex = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = ex & 1023, o = ex >> 10;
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
    if (cnt[e])   // each group's rows in token order: the same place in the group in every run
        for (int i = 0, p = base[e]; i < n; i++)
            if (ids[i] == e) {
                rows[p] = i / MK;
                pos[i] = p++;
            }
    for (int i = e; i < n; i += NE)
        if (slot[ids[i]] < 0)
            pos[i] = -1;
}

__global__ void k_swiglu_rows(const float* gu, float* h, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const float g = fminf(gu[i / FF * 2 * FF + i % FF], c), u = fminf(fmaxf(gu[i / FF * 2 * FF + FF + i % FF], -c), c);
    h[i] = g * sigm(g) * u;
}

__global__ void k_swiglu(float* g, const float* u, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = g[i] * sigm(g[i]) * u[i];
}

__global__ void k_moe_sum(const float* yd, const int* pos, const float* wts, const float* yr, const int* nmiss, float* z, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * DL)
        return;

    const int t = (int)(i / DL), d = (int)(i % DL);
    float s = *nmiss ? yr[i] : 0.f;
    if (yd)
        for (int k = 0; k < MK; k++) {
            const int p = pos[t * MK + k];
            if (p >= 0)
                s += wts[t * MK + k] * yd[(size_t)p * DL + d];
        }

    z[i] = s;
}

// a lot's output rows yd into the latent sums z of its nu tokens tok: token u's (assignment, row) pairs ent start[u] .. start[u + 1]
__global__ void __launch_bounds__(256)
    k_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z) {
    const int u = blockIdx.x, e0 = start[u], e1 = start[u + 1];
    float* y = z + (size_t)tok[u] * DL;
    for (int d = threadIdx.x; d < DL; d += blockDim.x) {
        float s = 0;
        for (int e = e0; e < e1; e++)
            s += wts[ent[2 * e]] * yd[(size_t)ent[2 * e + 1] * DL + d];
        y[d] += s;
    }
}

// ---- sampling: a row's probability mass, by blocks that each sum over their own best logit

__global__ void k_mass_part(const float* x, int n, const float* temp, double* part) {
    __shared__ float mx[256];
    __shared__ double sum[256];
    const int row = blockIdx.y, t = threadIdx.x, step = gridDim.x * 256;
    const float* r = x + (size_t)row * n;
    float m = -INFINITY;
    for (int i = blockIdx.x * 256 + t; i < n; i += step)
        m = fmaxf(m, r[i]);
    mx[t] = m;
    __syncthreads();
    for (int o = 128; o; o /= 2) {
        if (t < o)
            mx[t] = fmaxf(mx[t], mx[t + o]);
        __syncthreads();
    }
    m = mx[0];

    double s = 0;
    if (m > -INFINITY)
        for (int i = blockIdx.x * 256 + t; i < n; i += step)
            s += expf((r[i] - m) / temp[row]);
    sum[t] = s;
    __syncthreads();
    for (int o = 128; o; o /= 2) {
        if (t < o)
            sum[t] += sum[t + o];
        __syncthreads();
    }
    if (!t) {
        double* p = part + ((size_t)row * HY_ZB + blockIdx.x) * 2;
        p[0] = m;
        p[1] = sum[0];
    }
}

__global__ void k_mass_join(const double* part, const float* temp, double* z, int rows) {
    const int r = threadIdx.x + blockIdx.x * blockDim.x;
    if (r >= rows)
        return;
    const double* p = part + (size_t)r * HY_ZB * 2;
    double m = -INFINITY, s = 0;
    for (int b = 0; b < HY_ZB; b++)
        m = fmax(m, p[2 * b]);
    for (int b = 0; b < HY_ZB; b++)
        if (p[2 * b + 1] > 0)
            s += p[2 * b + 1] * exp((p[2 * b] - m) / temp[r]);
    z[r] = s;
}

// ---- the DFly drafter

// v = [a | b] normed each by its RMS and weights, a block a row
__device__ __forceinline__ void norm_pair(const float* a, const float* wa, const float* wb, float eps, float* out, float (*vb)[D / 256]) {
    constexpr int DT = D / 256;
    const int i = threadIdx.x;
    float sa = 0, sb = 0;
    for (int k = 0; k < DT; k++) {
        sa += a[i + k * 256] * a[i + k * 256];
        sb += (*vb)[k] * (*vb)[k];
    }

    sa = rsqrtf(block_sum(sa) / D + eps);
    sb = rsqrtf(block_sum(sb) / D + eps);
    for (int k = 0; k < DT; k++) {
        out[i + k * 256] = a[i + k * 256] * sa * wa[i + k * 256];
        out[D + i + k * 256] = (*vb)[k] * sb * wb[i + k * 256];
    }
}

__global__ void k_fuse_in(const float* x, const float* xh, const int* row, const float* en, const float* hn, float eps, float* out) {
    const int s = blockIdx.x;
    float v[D / 256];
    for (int k = 0; k < D / 256; k++)
        v[k] = xh[(size_t)row[s] * D + threadIdx.x + k * 256];
    norm_pair(x + (size_t)s * HY_DS * D, en, hn, eps, out + (size_t)s * 2 * D, &v);
}

__global__ void k_fuse_add(float* x, const float* f, const float* g0, const float* g1, const float* g2, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, s = i / D, d = i % D;
    if (s >= n)
        return;

    float* r = x + (size_t)s * HY_DS * D + d;
    const float v = f[(size_t)s * D + d];
    r[0] += g0[d] * v;
    r[D] += g1[d] * v;
    r[2 * D] += g2[d] * v;
}

__global__ void k_add(float* x, const float* y, const float* w, float eps) {
    float* r = x + (size_t)blockIdx.x * D;
    const float* v = y + (size_t)blockIdx.x * D;
    float ss = 0;
    if (w)
        for (int i = threadIdx.x; i < D; i += blockDim.x)
            ss += v[i] * v[i];
    const float rs = w ? rsqrtf(block_sum(ss) / D + eps) : 1.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        r[i] += v[i] * rs * (w ? w[i] : 1.f);
}

__global__ void k_lc_in(const float* h, const uint8_t* table, const int* did, int k, const float* hn, const float* en, float eps, float* out) {
    const int s = blockIdx.x;
    const uint8_t* r = table + (size_t)did[s * (HY_DS + 1) + k] * (D / 32 * 34);
    float v[D / 256];
    for (int j = 0; j < D / 256; j++) {
        const int i = threadIdx.x + j * 256;
        const uint8_t* b = r + i / 32 * 34;
        v[j] = __half2float(*(const __half*)b) * (float)(int8_t)b[2 + i % 32];
    }

    norm_pair(h + (size_t)(s * HY_DS + k) * D, hn, en, eps, out + (size_t)s * 2 * D, &v);
}

__global__ void k_scale(float* x, const float* s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] *= *s;
}

__global__ void k_lc_pick(const float* logits, const float* delta, int nv, const float* h, const float* low, const float* cw, const float* cb,
                          int k, int* did, float* conf) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int s = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float *lo = logits + (size_t)(s * HY_DS + k) * nv, *de = delta + (size_t)s * nv;
    float v = -INFINITY;
    int id = 1 << 30;
    for (int i = threadIdx.x; i < nv; i += blockDim.x)
        if (const float x = lo[i] + de[i]; x > v) {
            v = x;
            id = i;
        }

    auto better = [&](float ov, int oi) {
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    };
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        better(ov, oi);
    }

    if (!l) {
        bv[w] = v;
        bi[w] = id;
    }
    __syncthreads();
    float c = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        c += h[(size_t)(s * HY_DS + k) * D + i] * cw[i];
    if (threadIdx.x < 128)
        c += low[s * 128 + threadIdx.x] * cw[D + threadIdx.x];
    c = block_sum(c);
    if (!threadIdx.x) {
        for (int j = 1; j < 8; j++)
            better(bv[j], bi[j]);
        did[s * (HY_DS + 1) + k + 1] = id;
        conf[s * HY_DS + k] = sigm(c + *cb);
    }
}

}   // namespace

void hy_hc_in(const float* raw, const float* R, const float* scale, const float* base, const float* w, float eps, float heps, float mag,
              bool post, float* mix, float* out, int T, cudaStream_t st) {
    cu_launch(k_hc_in, T, 1024, 0, st, raw, R, scale, base, w, eps, heps, mag, (int)post, mix, out);
}

void hy_hc_post(float* R, const float* y, const float* ys, const float* mix, const float* w, float eps, int T, cudaStream_t st) {
    cu_launch(k_hc_post, T, 256, 0, st, R, y, ys, mix, w, eps);
}

void hy_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_rope, blocks((size_t)T * heads * (RD / 2), 256), 256, 0, st, x, T, heads, hd, ld, fr, m, r0);
}

void hy_headmm(const void* W, const float* x, int xh, float* y, int yh, int H, int N, int K, int T, cudaStream_t st) {
    if (T > 16) {
        op_gemmf(W, 2, x, y, T, N, K, H, st, xh, yh);
        return;
    }
    const dim3 g(H, N / 32);
    if (K == 192)
        cu_launch(k_headmm<192>, g, 256, 0, st, (const __nv_bfloat16*)W, x, xh, y, yh, H, N, T);
    else
        cu_launch(k_headmm<512>, g, 256, 0, st, (const __nv_bfloat16*)W, x, xh, y, yh, H, N, T);
}

void hy_q_rot(const float* q, float* qa, int H, int T, cudaStream_t st) {
    cu_launch(k_q_rot, blocks((size_t)T * H * RD, 256), 256, 0, st, q, qa, (size_t)T * H);
}

void hy_ring_put(const float* x, int n, void* ring, size_t sstride, int kvt, int T, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_ring_put, T, 128, 0, st, x, n, ring, sstride, kvt, m, r0);
}

void hy_pos_put(int* rpr, int T, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_pos_put, blocks(T, 64), 64, 0, st, rpr, T, m, r0);
}

void hy_kv_put(const float* kv, void* pages, int kvt, int T, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_kv_put, T, 128, 0, st, kv, pages, kvt, m, r0);
}

void hy_pool(const void* ring, size_t sstride, const int* rpr, const float* ape, const float* w, float eps, const float* fr, void* pages,
             int kvt, int T, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_pool, T, ID, 0, st, ring, sstride, rpr, ape, w, eps, fr, pages, kvt, m, r0);
}

void hy_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                  cudaStream_t st, int r0) {
    cu_launch(k_idx_score, dim3(blocks(cap, IT), nq), 256, 0, st, q, w, pages, kvt, sc, cap, t0, m, r0);
}

void hy_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st, int r0) {
    cu_launch(k_idx_top, nq, 1024, 0, st, sc, cap, sel, t0, m, r0);
}

void hy_attn(const float* q, int H, const void* ring, size_t sstride, const void* pages, const int* sel, int kvt, const float* sink,
             float* out, float* part, int T, const Meta* m, cudaStream_t st, const float* dk, int r0) {
    const int ns = T <= 16 ? 16 : T <= 64 ? 4 : T <= 128 ? 2 : 1;   // key splits: decode-sized steps fill the GPU
    cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem));
    cu_launch(k_attn, dim3(H / AB, T, ns), KW * 32, sizeof(AttnMem), st, q, H, ring, sstride, pages, sel, kvt, sink, out, part, m, r0, dk);
    if (ns > 1)
        cu_launch(k_attn_join, T * H, 128, 0, st, part, sink, H, out, ns);
}

void hy_gate(float* x, const float* g, size_t n, cudaStream_t st) {
    cu_launch(k_gate, blocks(n, 256), 256, 0, st, x, g, n);
}

void hy_engram_rows(float* e, const float* w, float eps, int T, cudaStream_t st) {
    cu_launch(k_engram_rows, T * NGH, 32, 0, st, e, w, eps);
}

void hy_engram(float* R, const float* e, const float* kv, const float* b, const float* g, const float* gamma, const float* hs, float eps,
               int T, cudaStream_t st) {
    cu_launch(k_engram, T, 256, 0, st, R, e, kv, b, g, gamma, hs, eps);
}

void hy_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
              int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_topk, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts);
    cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void hy_swiglu_rows(const float* gu, float* h, int rows, float c, cudaStream_t st) {
    cu_launch(k_swiglu_rows, blocks((size_t)rows * FF, 256), 256, 0, st, gu, h, (size_t)rows * FF, c);
}

void hy_swiglu(float* g, const float* u, size_t n, cudaStream_t st) {
    cu_launch(k_swiglu, blocks(n, 256), 256, 0, st, g, u, n);
}

void hy_moe_sum(const float* yd, const int* pos, const float* wts, const float* yr, const int* nmiss, float* z, int T, cudaStream_t st) {
    cu_launch(k_moe_sum, blocks((size_t)T * DL, 256), 256, 0, st, yd, pos, wts, yr, nmiss, z, T);
}

void hy_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts, cudaStream_t st) {
    cu_launch(k_topk, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts);
}

void hy_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z, int nu, cudaStream_t st) {
    cu_launch(k_lot_sum, nu, 256, 0, st, yd, tok, start, ent, wts, z);
}

void hy_mass(const float* x, int rows, int n, const float* temp, double* scratch, double* z, cudaStream_t st) {
    cu_launch(k_mass_part, dim3(HY_ZB, rows), 256, 0, st, x, n, temp, scratch);
    cu_launch(k_mass_join, blocks(rows, 32), 32, 0, st, (const double*)scratch, temp, z, rows);
}

void hy_fuse_in(const float* x, const float* xh, const int* row, const float* en, const float* hn, float eps, float* out, int n, cudaStream_t st) {
    cu_launch(k_fuse_in, n, 256, 0, st, x, xh, row, en, hn, eps, out);
}

void hy_fuse_add(float* x, const float* fused, const float* g0, const float* g1, const float* g2, int n, cudaStream_t st) {
    cu_launch(k_fuse_add, blocks((size_t)n * D, 256), 256, 0, st, x, fused, g0, g1, g2, n);
}

void hy_add(float* x, const float* y, const float* w, float eps, int T, cudaStream_t st) {
    cu_launch(k_add, T, 256, 0, st, x, y, w, eps);
}

void hy_lc_in(const float* h, const uint8_t* table, const int* did, int k, const float* hn, const float* en, float eps, float* out, int n,
              cudaStream_t st) {
    cu_launch(k_lc_in, n, 256, 0, st, h, table, did, k, hn, en, eps, out);
}

void hy_scale(float* x, const float* s, int n, cudaStream_t st) {
    cu_launch(k_scale, blocks(n, 128), 128, 0, st, x, s, n);
}

void hy_lc_pick(const float* logits, const float* delta, int nv, const float* h, const float* low, const float* cw, const float* cb, int k,
                int* did, float* conf, int n, cudaStream_t st) {
    cu_launch(k_lc_pick, n, 256, 0, st, logits, delta, nv, h, low, cw, cb, k, did, conf);
}
