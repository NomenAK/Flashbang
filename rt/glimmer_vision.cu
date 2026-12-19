// Muse Glimmer 1.5's vision encoder kernels (rt/glimmer_vision.h): f16 activations, f32 sums and residual
#include "glimmer_vision.h"
#include <cuda_fp16.h>

namespace {

constexpr int VP = 14, VD = 1536, VK = 592, HD = 96, NC = HD / 8;   // patch side, width, a patch's values padded, head size

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ float block_sum(float v) {
    __shared__ float s[32];
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (!(threadIdx.x & 31))
        s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++)
        t += s[i];
    __syncthreads();
    return t;
}

// a block per patch row
__global__ void k_patches(const uint8_t* img, int w, const int* perm, __half* out) {
    const int o = perm[blockIdx.x], y = o / (w / VP), x = o % (w / VP);
    for (int f = threadIdx.x; f < VK; f += blockDim.x) {
        __half v = __float2half(0.f);
        if (f < 3 * VP * VP) {
            const int ch = f / (VP * VP), ky = f / VP % VP, kx = f % VP;
            v = __float2half(img[((size_t)(y * VP + ky) * w + x * VP + kx) * 3 + ch] / 255.f * 2.f - 1.f);
        }
        out[(size_t)blockIdx.x * 2 * VK + f] = v;
        out[(size_t)blockIdx.x * 2 * VK + VK + f] = v;
    }
}

// a block per row; ggml_interpolate's bilinear: source coordinate (i + 0.5) / scale - 0.5, clamped
__global__ void k_pos(const float* table, int py, int px, const int* perm, float* X) {
    const int o = perm[blockIdx.x], y = o / px, x = o % px;
    const float fx = (x + 0.5f) / (px / 32.f) - 0.5f, fy = (y + 0.5f) / (py / 32.f) - 0.5f;
    const int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    const int xa = min(max(x0, 0), 31), xb = min(max(x0 + 1, 0), 31), ya = min(max(y0, 0), 31), yb = min(max(y0 + 1, 0), 31);
    const float dx = fminf(fmaxf(fx - xa, 0.f), 1.f), dy = fminf(fmaxf(fy - ya, 0.f), 1.f);
    const float *a = table + (size_t)(ya * 32 + xa) * VD, *b = table + (size_t)(ya * 32 + xb) * VD;
    const float *c = table + (size_t)(yb * 32 + xa) * VD, *d = table + (size_t)(yb * 32 + xb) * VD;
    for (int i = threadIdx.x; i < VD; i += blockDim.x)
        X[(size_t)blockIdx.x * VD + i] += a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
}

// a row's LayerNorm in registers (a block of 256): v[k] is column threadIdx.x + 256 k
__device__ void ln_row(const float* r, const float* w, const float* b, float eps, float* v) {
    float s = 0, q = 0;
#pragma unroll
    for (int k = 0; k < VD / 256; k++) {
        v[k] = r[threadIdx.x + k * 256];
        s += v[k];
    }

    const float mean = block_sum(s) / VD;
#pragma unroll
    for (int k = 0; k < VD / 256; k++)
        q += (v[k] - mean) * (v[k] - mean);
    const float rs = rsqrtf(block_sum(q) / VD + eps);
#pragma unroll
    for (int k = 0; k < VD / 256; k++) {
        const int i = threadIdx.x + k * 256;
        v[k] = (v[k] - mean) * rs * w[i] + b[i];
    }
}

__global__ void __launch_bounds__(256) k_ln(const float* x, const float* w, const float* b, void* y, bool f32, float eps) {
    float v[VD / 256];
    ln_row(x + (size_t)blockIdx.x * VD, w, b, eps, v);
#pragma unroll
    for (int k = 0; k < VD / 256; k++) {
        const size_t i = (size_t)blockIdx.x * VD + threadIdx.x + k * 256;
        if (f32)
            ((float*)y)[i] = v[k];
        else
            ((__half*)y)[i] = __float2half(v[k]);
    }
}

__global__ void __launch_bounds__(256)
    k_merge(const float* x, const float* w, const float* b, const int* perm, int px, __half* y, float eps) {
    float v[VD / 256];
    ln_row(x + (size_t)blockIdx.x * VD, w, b, eps, v);
    const int o = perm[blockIdx.x], py = o / px, pxx = o % px;
    __half* r = y + ((size_t)(py / 2 * (px / 2) + pxx / 2) * 4 + py % 2 * 2 + pxx % 2) * VD;
#pragma unroll
    for (int k = 0; k < VD / 256; k++)
        r[threadIdx.x + k * 256] = __float2half(v[k]);
}

// a thread per pair of q or k: rows of q | k | v are 3 x 768 pairs, q's and k's the first 1536
__global__ void k_rope(__half2* qkv, const int* perm, int px, int n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * VD)
        return;

    const int r = (int)(i / VD), c = (int)(i % VD), j = c % 48, o = perm[r];
    float s, cs;
    sincosf((j < 24 ? o % px + 1 : o / px + 1) * powf(10000.f, -(float)(j % 24) / 24), &s, &cs);
    __half2* p = qkv + (size_t)r * (3 * VD / 2) + c;
    const float2 v = __half22float2(*p);
    *p = __floats2half2_rn(v.x * cs - v.y * s, v.x * s + v.y * cs);
}

// tensor-core pieces: async 16-byte copies, ldmatrix, mma m16n8k16 (f16 in, f32 sums)
__device__ __forceinline__ uint32_t sptr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sptr(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}
// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major)
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}

// flash attention as rt/ops.cu's k_vis_attn, for heads of 96 and windows: a block per 64 queries of a head, a warp per 16
// of them; 64-key tiles of K and V in shared memory (rows of AL halves: conflict-free ldmatrix), the next tile's keys
// loading during the softmax and P V, its values during the next q.k. The block runs over the keys of its first row's
// window to its last's; a row's keys outside its own window score -inf
constexpr int AQ = 64, AK = 64, AL = HD + 8;

__global__ void __launch_bounds__(128) k_attn(const __half* qkv, __half* out, int n, const int* win) {
    constexpr int W = 3 * VD;
    __shared__ __align__(16) __half Ks[AK * AL], Vs[AK * AL];   // Vs holds the queries first
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, h = blockIdx.y, q0 = blockIdx.x * AQ;
    const int g = lane >> 2, t = lane & 3;
    auto load = [&](__half* s, int r0, int part) {   // 64 rows of the head's q, k or v: NC x 16 bytes each
        for (int i = tid; i < 64 * NC; i += 128) {
            const int r = i / NC, c = (i % NC) * 8;
            cp16(s + r * AL + c, qkv + (size_t)min(r0 + r, n - 1) * W + part * VD + h * HD + c);
        }
    };

    const int kb = win ? win[2 * q0] : 0, ke = win ? win[2 * min(q0 + AQ - 1, n - 1) + 1] : n;
    int lo[2], hi[2];   // rows g and g + 8: their keys
    for (int r = 0; r < 2; r++) {
        const int q = min(q0 + wid * 16 + g + r * 8, n - 1);
        lo[r] = win ? win[2 * q] : 0;
        hi[r] = win ? win[2 * q + 1] : n;
    }

    load(Vs, q0, 0);
    cp_commit();
    load(Ks, kb, 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    uint32_t qf[HD / 16][4];   // the warp's 16 queries
#pragma unroll
    for (int k = 0; k < HD / 16; k++)
        ldsm4(qf[k], Vs + (wid * 16 + (lane & 15)) * AL + k * 16 + (lane >> 4) * 8);
    __syncthreads();
    load(Vs, kb, 2);
    cp_commit();
    const float sc = rsqrtf((float)HD) * 1.44269504f;                   // and log2 e, for exp2f
    float o[NC][4] = {}, mx[2] = { -1e30f, -1e30f }, l[2] = { 0, 0 };   // rows g and g + 8
    const __half* kp = Ks + ((lane >> 4) * 8 + (lane & 7)) * AL + ((lane >> 3) & 1) * 8;
    const __half* vp = Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * AL + (lane >> 4) * 8;
    for (int j0 = kb; j0 < ke; j0 += AK) {
        cp_wait<1>();   // this tile's keys
        __syncthreads();
        float s[8][4] = {};
#pragma unroll
        for (int k = 0; k < HD / 16; k++)
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t r[4];
                ldsm4(r, kp + j * 8 * AL + k * 16);
                mma(s[j], qf[k], r);
                mma(s[j + 1], qf[k], r + 2);
            }

        __syncthreads();
        if (j0 + AK < ke)
            load(Ks, j0 + AK, 1);
        cp_commit();
        float m2[2] = { mx[0], mx[1] };
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = j0 + j * 8 + 2 * t + (e & 1), r = e >> 1;
                s[j][e] = key >= lo[r] && key < hi[r] ? s[j][e] * sc : -INFINITY;
                m2[r] = fmaxf(m2[r], s[j][e]);
            }
        float cf[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            m2[r] = fmaxf(m2[r], __shfl_xor_sync(~0u, m2[r], 1));
            m2[r] = fmaxf(m2[r], __shfl_xor_sync(~0u, m2[r], 2));
            cf[r] = exp2f(mx[r] - m2[r]);
            mx[r] = m2[r];
            l[r] *= cf[r];
        }

        uint32_t pf[4][4];   // P as the A operand: key tiles 2k and 2k + 1 make k16 step k
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float p0 = exp2f(s[j][0] - mx[0]), p1 = exp2f(s[j][1] - mx[0]);
            const float p2 = exp2f(s[j][2] - mx[1]), p3 = exp2f(s[j][3] - mx[1]);
            l[0] += p0 + p1;
            l[1] += p2 + p3;
            pf[j >> 1][(j & 1) * 2] = h2u(p0, p1);
            pf[j >> 1][(j & 1) * 2 + 1] = h2u(p2, p3);
        }
#pragma unroll
        for (int d = 0; d < NC; d++) {
            o[d][0] *= cf[0];
            o[d][1] *= cf[0];
            o[d][2] *= cf[1];
            o[d][3] *= cf[1];
        }

        cp_wait<1>();   // this tile's values
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int d = 0; d < NC; d += 2) {
                uint32_t r[4];
                ldsm4t(r, vp + k * 16 * AL + d * 8);
                mma(o[d], pf[k], r);
                mma(o[d + 1], pf[k], r + 2);
            }

        __syncthreads();
        if (j0 + AK < ke)
            load(Vs, j0 + AK, 2);
        cp_commit();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(~0u, l[r], 1);
        l[r] += __shfl_xor_sync(~0u, l[r], 2);
        l[r] = 1.f / l[r];
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int q = q0 + wid * 16 + g + r * 8;
        if (q >= n)
            continue;

        __half* orow = out + (size_t)q * VD + h * HD + 2 * t;
#pragma unroll
        for (int d = 0; d < NC; d++)
            *(__half2*)(orow + d * 8) = __floats2half2_rn(o[d][2 * r] * l[r], o[d][2 * r + 1] * l[r]);
    }
}

}   // namespace

void gl_vis_patches(const uint8_t* img, int w, const int* perm, int n, void* out, cudaStream_t st) {
    k_patches<<<n, 256, 0, st>>>(img, w, perm, (__half*)out);
}

void gl_vis_pos(const float* table, int py, int px, const int* perm, float* X, int n, cudaStream_t st) {
    k_pos<<<n, 256, 0, st>>>(table, py, px, perm, X);
}

void gl_vis_ln(const float* x, const float* w, const float* b, void* y, bool f32, int rows, float eps, cudaStream_t st) {
    k_ln<<<rows, 256, 0, st>>>(x, w, b, y, f32, eps);
}

void gl_vis_rope(void* qkv, const int* perm, int px, int n, cudaStream_t st) {
    k_rope<<<blocks((size_t)n * VD, 256), 256, 0, st>>>((__half2*)qkv, perm, px, n);
}

void gl_vis_attn(const void* qkv, void* out, int n, const int* win, cudaStream_t st) {
    k_attn<<<dim3(blocks(n, AQ), 16), 128, 0, st>>>((const __half*)qkv, (__half*)out, n, win);
}

void gl_vis_merge(const float* x, const float* w, const float* b, const int* perm, int px, void* y, int n, float eps, cudaStream_t st) {
    k_merge<<<n, 256, 0, st>>>(x, w, b, perm, px, (__half*)y, eps);
}
