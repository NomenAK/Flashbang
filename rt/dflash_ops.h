#pragma once
// GPU ops of the DFlash2 drafters (rt/dflash.cu; rt/qfn.h's Dflash), beside rt/ops.h's, for a drafter's shape S. f32
// activations, row-major [rows][n]; the step's varying sizes come from its Meta, so a captured graph serves every later
// step with the same row count. Its draft blocks are segments of BS rows (s0, sn, sslot, pos).
#include "ops.h"

namespace dfl {
// every drafter's: 5 layers with heads of 128 and the 2-tap dynamic convolutions in groups of 16 channels, a block of 8
// rows, a window of 2048 positions; the selector's top 16 candidates and its rank of 256; the taps of 5 target layers
constexpr int HD = 128, NL = 5, BS = 8, WIN = 2048, NT = 5, CG = 16, TOPK = 16, RANK = 256;
constexpr int SPLIT = 16;        // the attention's key splits over the step's blocks

// a drafter's shape: its width (the target's), q heads over KV heads, SwiGLU, whether a block's rows see only those before,
// the branches of a tapped row (their mean is the tap), the tokens and logit rows of its model's steps at most
template <int D_, int NH_, int NKV_, int FF_, bool CAUSAL_, int TB_ = 1, int MT_ = MT, int MS_ = MS> struct Shape {
    static constexpr int D = D_, NH = NH_, NKV = NKV_, FF = FF_, TB = TB_;
    static constexpr bool CAUSAL = CAUSAL_;
    static constexpr int RING = WIN + MT_;                          // context positions a slot keeps per layer: the window and a step's rows
    static constexpr int MSR = MS_, NDM = MS_ / BS;                 // block rows, draft blocks a step
    static constexpr int G = NH / NKV;                              // q heads a KV head
    static constexpr int QKV = (NH + 2 * NKV) * HD;                 // a block row's q | k | v
    static constexpr int KVW = NKV * HD;                            // K (or V) a position
    static constexpr int DYN = 2 * 2 * (D / CG);                    // a row's convolution coefficients: [side][tap][group]
    static constexpr int PART = NDM * (NH / 4) * SPLIT * 32 * (HD + 2);   // the attention's scratch, floats
    static constexpr size_t RB = (size_t)NL * RING * 2 * KVW * 2;   // a slot's context ring, bytes
};
using Flash = Shape<2560, 32, 8, 7680, false, 4>;   // incoai's for Qwen3.8 Flash Next
using A3B = Shape<2048, 16, 2, 6144, true>;         // RadixArk's for Qwen4 35B A3B
using D27 = Shape<5120, 32, 8, 17408, false>;       // z-lab's for Qwen3.8 27B
using Mg = Shape<6656, 32, 8, 19968, false>;        // Meta's for Muse Glimmer 1.5
using Glm = Shape<4096, 32, 8, 12288, false, 4, 1024, MSX>;   // incoai's for GLM 5.3 Flash
}

// x (T rows of TB branches of D), the branches' mean, into the taps' slot k: taps[t][k] (rows of NT D)
template <class S> void df_tap(const float* x, float* taps, int k, int T, cudaStream_t st);
// each layer's k_norm (HD floats)
struct DfNorms {
    const float* w[dfl::NL];
};
// the context K and V of the step's rows into the ring of their slot (slots below nring; bf16 [slot][layer][RING]
// [K | V][KVW], position p at p % RING): kv [layer][T2 rows][K | V] (row stride 2 KVW, layers lstride floats apart), K
// RMS-normed per head with kn and rotated (NeoX, base theta) at the position
template <class S>
void df_ctx(const float* kv, size_t lstride, DfNorms kn, float eps, float theta, void* ring, int nring, int T, const Meta* m, cudaStream_t st);
// the block rows' convolution of side s around a sublayer: y[t] = (base[s][0] + dyn[t][s][0]) x[t] + (base[s][1] +
// dyn[t][s][1]) x[t - 1] (not before the block's first row), the coefficients per group of CG channels; add: y += that
template <class S> void df_conv(const float* x, const float* dyn, const float* base, int s, float* y, bool add, int n, cudaStream_t st);
// q (NH heads) and k (NKV) of each row of qkv (rows of QKV) RMS-normed per head with qn, kn and rotated at its position
template <class S> void df_qk(float* qkv, const float* qn, const float* kn, float eps, float theta, int n, const Meta* m, cudaStream_t st);
// each block's attention: row i over the context positions before the block within the window (p_q - p_k < WIN) and
// the block's rows (CAUSAL: 0 .. i); the ring's layer `layer`; o rows of NH HD. part: PART floats
template <class S> void df_attn(const float* qkv, const void* ring, int layer, float* o, int nd, const Meta* m, float* part, cudaStream_t st);
// h[t][j] = silu(gu[t][j]) gu[t][FF + j]
template <class S> void df_swiglu(const float* gu, float* h, int n, cudaStream_t st);
// the selector's walk over each block's positions 1 .. BS - 1: the best TOPK of row r = g (BS - 1) + i - 1's candidates
// (op_sample_cand's cval / cidx / ccnt, ccap a row), scored by logit + sum_r prev[pred][r] gate[r] next[cand][r] (pred:
// the token before; gate: rows of RANK; the codebooks bf16 rows of RANK); the best is did[i ndm + g], its softmax
// probability over the TOPK conf[i ndm + g] (ndm: the shape's NDM). did[g]: each block's first token
void df_walk(const float* cval, const int* cidx, const int* ccnt, int ccap, const float* gate, const void* prev, const void* next, int* did,
             float* conf, int ndm, int nd, cudaStream_t st);
