#pragma once
// GPU ops of Mistral 5 Nano (rt/m5n.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads the
// step's varying sizes from its Meta (or takes T), so a captured graph serves every later step with the same token count.
#include "ops.h"

// ---- the wide residual: R rows of 3 streams of 3072
// out[t] = RMSNorm(sum_s sigmoid(lg[s]) R[t][s]; w): a sublayer's read (independent gates, not a softmax)
void m5n_read(const float* R, const float* lg, const float* w, float eps, float* out, int T, cudaStream_t st);
// m5n_read fused with int8 per-32 quantization into (aq, as); out may be null if only quantized activations are needed
void m5n_read_quant(const float* R, const float* lg, const float* w, float eps, float* out, int8_t* aq, float* as, int T, cudaStream_t st);
// the same of rows idx[0 .. n - 1] of R (idx on the device)
void m5n_read_rows(const float* R, const int* idx, const float* lg, const float* w, float eps, float* out, int n, cudaStream_t st);
// R[t][s] = R[t][s] (1 - 0.1 sigmoid(-rl[s])) + 2 sigmoid(wl[s]) u[t], u = y + y2 (y2 may be null): a sublayer's write
void m5n_write(float* R, const float* y, const float* y2, const float* wl, const float* rl, int T, cudaStream_t st);

// ---- gated delta product: the gated delta rule with 3 Householder steps a token, over each segment's tokens with its
// slot's state (rt/ops.h Meta: its buffers and checkpoints, as op_gdn's). q: rows of 24 heads of 128, k: 24 x 3 x 128
// (head, step), each 128 L2-normed; v: 24 x 3 x 64; a: the decay's logits (24 a row), b: beta's (24 x 3). Per head and
// token: for j = 0, 1, 2: (j = 0: S *= exp(-exp(A_log[h]) softplus(a + dtb[h]))); S += k_j (sigmoid(b_j) (v_j - S^T k_j))^T;
// then y = S^T q / sqrt(128) (q L2-normed). State [head][k 128][v 64] in format sfmt (0 f32, 1 f16, 2 bf16) at S + its
// buffer * sstride; a token with a checkpoint (ckpt_ahead) stores the state after its third step
void m5n_gdp(const float* q, const float* k, const float* v, const float* a, const float* b, const float* A_log, const float* dtb,
             void* S, int sfmt, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st);
// y = RMSNorm_64(o silu(z)) w: the output gate, then RMS over each head's 64, times w [1536]; rows of 1536 (y may be o)
void m5n_gate_norm(const float* o, const float* z, const float* w, float eps, float* y, int T, cudaStream_t st);
// m5n_gate_norm fused with int8 per-32 quantization into (aq, as)
void m5n_gate_norm_quant(const float* o, const float* z, const float* w, float eps, int8_t* aq, float* as, int T, cudaStream_t st);
// decode-sized GDP fusion (T <= 16): fuses 3x conv4+SiLU (q, k, v), 2x L2 head norm (q, k), m5n_gdp (with state & tail
// checkpoints), m5n_gate_norm, and (when aq != null) per-32 int8 quantization into (aq, as) instead of writing float y
void m5n_gdp_fused(const float* q, const float* k, const float* v, const float* a, const float* b, const float* z, const float* cq,
                   const float* ck, const float* cv, const float* A_log, const float* dtb, const float* onorm, float eps, float* tail,
                   size_t cstride, void* S, int sfmt, size_t sstride, float* y, int8_t* aq, float* as, int T, const Meta* m,
                   cudaStream_t st);
// two F32 GEMVs W1[N1][K] and W2[N2][K] over the same X[M][K] in one launch (M <= 8, K % 4 == 0): GDP decay + beta
void m5n_gemvf2(const float* W1, int N1, float* Y1, const float* W2, int N2, float* Y2, const float* X, int M, int K, cudaStream_t st);
// prefill parallel-in-T conv4 + SiLU with the L2 head norm over 128 channels fused (q and k), bit-identical to
// op_conv_silu + op_l2heads. C % 128 == 0; tmp needs at least 6 * ceil(T / 64) * C floats (x suffices for T >= 64, C <= 3*D)
void m5n_conv_silu_par(float* x, float* tail, size_t tstride, const float* w, float* tmp, int T, int C, const Meta* m,
                       cudaStream_t st);

// ---- sparse MQA: 16 heads of 256 over one K and one V head, no positional encoding, scores / 16
// a layer's page: [KP][K 256 | V 256], then [KP][index key 128], format kvt (rt/ops.h KV_*)
constexpr size_t M5N_PAGE = (size_t)KP * (2 * 256 + 128);
// the step's K, V and index keys into their pages
void m5n_kv_put(const float* k, const float* v, const float* ik, void* pages, int kvt, int T, const Meta* m, cudaStream_t st);
// the indexer's scores of queries t0 .. t0 + nq - 1 that see more than 2048 positions (pos >= 2048): sc[q][j] =
// sum over the 4 heads of w[h] relu(q_h . key_j) for j <= pos (rows of cap; the keys in f16, q as two f16 parts, f32
// sums), the same bits whatever other queries the call holds; q rows of 4 x 128, w rows of 4 (already scaled by
// 1 / sqrt(512))
void m5n_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                   cudaStream_t st);
// each such query's best 2048 positions (ties: the lower position), ascending, into sel[t][2048]
void m5n_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st);
// attention of q rows (16 x 256): a query at pos < 2048 sees positions 0 .. pos, else its 2048 selected ones; softmax of
// q . K / 16, out rows of 16 x 256 = sum p V. part: M5N_PART floats (the split keys' partial sums of decode-sized steps)
constexpr size_t M5N_PART = (size_t)16 * 16 * 16 * 258;
void m5n_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, int T, const Meta* m, cudaStream_t st);
// y = (x - mean) / sqrt(var + eps) w + b, rows of n (n <= 3072)
void m5n_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, cudaStream_t st);
// m5n_layernorm fused with int8 per-32 quantization into (aq, as) (n % 256 == 0)
void m5n_layernorm_quant(const float* x, const float* w, const float* b, int8_t* aq, float* as, int rows, int n, float eps,
                         cudaStream_t st);

// ---- FFN
// routing: per token the sigmoid p of the 512 router logits; the 10 best by p + b (ties: the lower expert); weights
// p / (their sum) * scale; then the resident experts' plan (as op_moe_plan: slot[e] the expert's cache slot or -1, the
// misses counted in nmiss for the CPU)
void m5n_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
               int* rows, int* pos, int* nmiss, cudaStream_t st);
// routing without the single-warp group plan (long steps that plan in lots): pos[i] = slot[ids[i]] (>= 0 resident, -1 miss)
// and *nmiss incremented by the misses (zeroed by the caller)
void m5n_route_mark(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* pos, int* nmiss,
                    cudaStream_t st);
// the plan alone, of the ids already routed, against another slot map (a prefill's streamed batch of experts)
void m5n_moe_plan(const int* ids, const int* slot, int T, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss, cudaStream_t st);
// h = max(0, c tanh(x / c))^2, n values (h may be x)
void m5n_relu2(const float* x, float* h, size_t n, float c, cudaStream_t st);
// m5n_relu2 fused with int8 per-32 quantization into (aq, as) (n % 32 == 0); rn (device): only the first *rn - r0 rows
// of cols values (0 .. n / cols; null: all n)
void m5n_relu2_quant(const float* x, int8_t* aq, float* as, size_t n, float c, cudaStream_t st, const int* rn = nullptr, int r0 = 0,
                     int cols = 1);
// yg[t] = sum over the token's resident experts k of wts[t][k] yd[pos[t][k]] (rows of 768; pos -1: not resident)
void m5n_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st);
// resident experts in lots of LA rows (ascending expert id, token order; counted by chunks of M5N_LOT_TOKENS, at most
// M5N_NLOT_MAX lots): per lot lng[k], lgs[k][NE], loff[k][NE + 1]; pos[i] row or -1, rows[r] token, *rn total rows
constexpr int M5N_LOT_TOKENS = 128, M5N_NLOT_MAX = 64;
void m5n_lot_plan(const int* ids, const int* slot, int T, int LA, int nl, int* lcnt, int* gb, int* lng, int* lgs, int* loff, int* rn,
                  int* pos, int* rows, cudaStream_t st);
// yg[t] (= if first, else +=) the sum over the token's experts k with rows in lo .. lo + LA of wts[t][k] yd[pos[t][k] - lo]
// (in k order, as m5n_moe_gather's; nothing past the rows *rn but the first lot)
void m5n_lot_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, int lo, int LA, const int* rn, bool first,
                    cudaStream_t st);
// a stream batch's rows added to yg: nu tokens tok, token u's (assignment, row) pairs ent[start[u] .. start[u + 1]] in its
// experts' order (as m5n_moe_gather's sum, then added)
void m5n_moe_scatter(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* yg, int nu,
                     cudaStream_t st);
// the routed experts' latent sum r = yg (if yg) + yr (the CPU's, mapped host memory, if *nmiss), RMS-normed: out[t] =
// RMSNorm(r[t]; w), rows of 768
void m5n_latent_norm(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, float* out, int T, cudaStream_t st);
// m5n_latent_norm fused with int8 per-32 quantization into (aq, as)
void m5n_latent_norm_quant(const float* yg, const float* yr, const int* nmiss, const float* w, float eps, int8_t* aq, float* as, int T,
                           cudaStream_t st);

// ---- MTP
// out[i] = row ids[i] of a Q8_0 table of rows of 3072 (it may be mapped host memory), i < n: the chain's drafts' embeddings
void m5n_embed_q8(const uint8_t* table, const int* ids, int n, float* out, cudaStream_t st);
