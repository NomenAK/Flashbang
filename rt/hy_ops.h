#pragma once
// GPU ops of Hy4.1 Flash (rt/hy.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads the step's
// varying sizes from its Meta, so a captured graph serves every later step with the same token count. r0: the step's row of the
// first of the T tokens (a pass of a longer step).
#include "ops.h"

// ---- identity hyper-connections, 4 streams of 3072
// a sublayer's coefficients from raw = fn . R (before the RMS of R's 4 x 3072): per token mix = [pre 4 | post 4] =
// sigmoid(raw s0 / rms + b) + heps, mag sigmoid(raw s1 / rms + b) + heps; its input out[t] = RMSNorm(sum_c pre[t][c] R[t][c]; w).
// post false (the head): raw rows of 4, one scale, no post
void hy_hc_in(const float* raw, const float* R, const float* scale, const float* base, const float* w, float eps, float heps, float mag,
              bool post, float* mix, float* out, int T, cudaStream_t st);
// R[t][k] += post[t][k] RMSNorm(y[t] + ys[t]; w) (ys null: y alone)
void hy_hc_post(float* R, const float* y, const float* ys, const float* mix, const float* w, float eps, int T, cudaStream_t st);

// ---- attention
// per slot, positions % HY_RING: a window layer's rows [576], or a sparse layer's pool values [128] and then its gates [128].
// A step is at most HY_RING - 511 tokens
constexpr int HY_RING = 1024;
// a sparse layer's page: [KP][576] latents and rotated keys, [KP / 4][128] pooled keys, format kvt
constexpr size_t HY_PAGE = (size_t)KP * 576 + KP / 4 * 128;

// interleaved 3-axis rotary embedding of the last 64 dims of each head of hd (token t at m->rp[t]; pairs 0 .. 29 take axes
// t, row, col in turn, the last two t), rows ld floats apart
void hy_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, cudaStream_t st, int r0 = 0);
// y[t][h] = W[h] x[t][h] for H heads: W bf16 [H][N][K], K 192 or 512; heads xh (x) and yh (y) floats apart
void hy_headmm(const void* W, const float* x, int xh, float* y, int yh, int H, int N, int K, int T, cudaStream_t st);
// y[t][h * 576 + 512 ..] = x[t][h * 256 + 192 ..]: q's rotary dims beside its absorbed ones
void hy_q_rot(const float* q, float* qa, int H, int T, cudaStream_t st);
// rows of n into the ring of the token's slot: ring + slot * sstride + (pos % HY_RING) * n
void hy_ring_put(const float* x, int n, void* ring, size_t sstride, int kvt, int T, const Meta* m, cudaStream_t st, int r0 = 0);
// the rotary positions of the step's tokens into theirs: [slot][HY_RING][3]
void hy_pos_put(int* rpr, int T, const Meta* m, cudaStream_t st, int r0 = 0);
void hy_kv_put(const float* kv, void* pages, int kvt, int T, const Meta* m, cudaStream_t st, int r0 = 0);
// the pooled key of each pool a token completes (position % 4 == 3): per dim, the softmax over the pool's 4 positions of
// gate + ape[i] weighs their values (from the ring); RMSNorm with w, rotated at the pool's first position, into its page
void hy_pool(const void* ring, size_t sstride, const int* rpr, const float* ape, const float* w, float eps, const float* fr, void* pages,
             int kvt, int T, const Meta* m, cudaStream_t st, int r0 = 0);
// the indexer's scores of queries t0 .. t0 + nq - 1 with more than 511 earlier pools (j < pos / 4): sum over the 16 heads of
// relu(q_h . pooled_j) w_h / sqrt(16 x 128), into sc[q][j] (rows of cap); then each one's best 511, ascending, into sel[t][511]
void hy_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                  cudaStream_t st, int r0 = 0);
void hy_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st, int r0 = 0);
// attention of H heads (q rows of H x 576) over one shared K, V its first 512 dims, scores / 16, a learned sink per head: the
// window's keys (ring non-null: positions pos - 511 .. pos), or a sparse layer's (pages): every position while the query has at
// most 511 earlier pools, else its selected pools' and its own pool's up to pos. out rows of H x 512; part: HY_PART floats.
// dk (the drafter's rows, HY_DS a segment, else null): a row's keys are those its source would see, the token before its
// segment's first row (its picks at sel row m->s0[segment]), and the segment's own rows of dk [T][576] up to itself
constexpr int HY_DS = 7;
constexpr size_t HY_PART = (size_t)16 * 64 * 16 * 514;
void hy_attn(const float* q, int H, const void* ring, size_t sstride, const void* pages, const int* sel, int kvt, const float* sink,
             float* out, float* part, int T, const Meta* m, cudaStream_t st, const float* dk = nullptr, int r0 = 0);
// x *= sigmoid(g)
void hy_gate(float* x, const float* g, size_t n, cudaStream_t st);

// ---- Engram
// the looked-up rows [T][16][96] as the model reads them: each RMS-normed, times its head's w[16][96] (the E4M3 rounding it was
// trained with is in the package's rows); an image token's rows are zeros and stay zeros
void hy_engram_rows(float* e, const float* w, float eps, int T, cudaStream_t st);
// kv + b: rows of [key 4 x 3072 | value 3072]; per stream c a gate sigmoid(signed sqrt(RMSNorm(R_c) . RMSNorm(key_c) . g_c /
// sqrt(3072))); R_c += gamma RMSNorm(value) (gate_c + hs_c). Tokens whose rows e are zeros keep their R
void hy_engram(float* R, const float* e, const float* kv, const float* b, const float* g, const float* gamma, const float* hs, float eps,
               int T, cudaStream_t st);

// ---- FFN
// routing: per token sigmoid of the 512 router logits, the 16 best with bias b, weights their scores over their sum times
// scale; then the resident experts' plan (as op_moe_plan)
void hy_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
              int* rows, int* pos, int* nmiss, cudaStream_t st);
// a long step's: the routing alone; and a lot's output rows yd added to the latent sums z of its nu tokens tok, token u's
// (assignment, row) pairs ent[start[u]] .. ent[start[u + 1]]
void hy_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts, cudaStream_t st);
void hy_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z, int nu, cudaStream_t st);
// silu(min(g, c)) clamp(u, -c, c): rows of [gate 1536 | up 1536] into h rows of 1536; or, unclamped, g *= .. in place
void hy_swiglu_rows(const float* gu, float* h, int rows, float c, cudaStream_t st);
void hy_swiglu(float* g, const float* u, size_t n, cudaStream_t st);
// z[t] = sum over the token's resident experts k of wts * yd[pos] (yd null: none) + yr (the CPU's, mapped host memory, if
// *nmiss), rows of the latent 1536
void hy_moe_sum(const float* yd, const int* pos, const float* wts, const float* yr, const int* nmiss, float* z, int T, cudaStream_t st);

// sampling: z[r] = the sum over row r's n logits x of exp((x - their best) / temp[r]); scratch: rows * HY_ZB * 2 doubles
constexpr int HY_ZB = 64;
void hy_mass(const float* x, int rows, int n, const float* temp, double* scratch, double* z, cudaStream_t st);

// ---- the DFly drafter: n segments of HY_DS rows (device ints did [n][HY_DS + 1]: the token before each row, then the drafts)
// out[i] = [RMSNorm(x[i HY_DS]; en) | RMSNorm(xh[row[i]]; hn)], rows of 2 x 3072
void hy_fuse_in(const float* x, const float* xh, const int* row, const float* en, const float* hn, float eps, float* out, int n, cudaStream_t st);
// x[i HY_DS + k] += g_k fused[i] for the first three rows of each segment
void hy_fuse_add(float* x, const float* fused, const float* g0, const float* g1, const float* g2, int n, cudaStream_t st);
// x += RMSNorm(y; w), rows of 3072 (w null: x += y)
void hy_add(float* x, const float* y, const float* w, float eps, int T, cudaStream_t st);
// the logit correction's input for draft k: out[i] = [RMSNorm(h[i HY_DS + k]; hn) | RMSNorm(E[did[i][k]]; en)], E the token
// table's Q8_0 rows
void hy_lc_in(const float* h, const uint8_t* table, const int* did, int k, const float* hn, const float* en, float eps, float* out, int n,
              cudaStream_t st);
void hy_scale(float* x, const float* s, int n, cudaStream_t st);   // x *= *s
// draft k: did[i][k + 1] = argmax(logits[i HY_DS + k] + delta[i]), conf[i][k] = sigmoid(cw . [h | low[i]] + *cb)
void hy_lc_pick(const float* logits, const float* delta, int nv, const float* h, const float* low, const float* cw, const float* cb, int k,
                int* did, float* conf, int n, cudaStream_t st);
