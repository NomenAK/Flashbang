#pragma once
// Mistral 5 Nano (M5N, tool/m5n_pack.py's mistral5n) on the runtime, with GLM's shape of it (rt/glm.h): pipeline
// stages by block range, the hottest experts resident and the misses on the CPU, one step per wave of segments, QFN's
// recurrent-state buffers. The forward pass (RUNTIME.md 2.9, Mistral's MistralLarge5ForCausalLM):
//   S_s = E[tok] (3 streams); per block: x = read(S; attn), the shortcut xs = read(S; short) of the same S (MoE blocks),
//   the mixer's y, S = write(S, y; attn); then the FFN (if any): xf = read(S; ffn), u = dense(xf), or the latent MoE of
//   xs plus the shared expert of xf, S = write(S, u; ffn). read(S) = RMSNorm(sum_s sigmoid(r_s) S_s; w);
//   write(S, u) = S_s (1 - 0.1 sigmoid(-k_s)) + 2 sigmoid(w_s) u. logits = W_out read(S; output)
//   GDP (32 blocks): q, k, v = SiLU(causal conv4(W x)), 24 heads of 128 (k, v: 3 Householder steps a token, v of 64), q and
//   each k L2-normed; per token the gated delta rule 3 times (the decay exp(-exp(A_log) softplus(a + dt_bias)) before the
//   first), out = W_o (RMSNorm_64(o silu(W_g x)) w)
//   MQA (8 blocks): 16 heads of 256 over one K and V head, no positions, scores / 16; a query sees every position up to
//   2048, then the 2048 its indexer scores best (4 heads of 128, sum_h w_h relu(q_h . k_j), LayerNorm-ed keys)
//   MoE: 10 of 512 experts by sigmoid scores with a bias (the weights the scores over their sum times 3.16), in a 768-wide
//   latent: r = W_up RMSNorm(sum_e w_e W2_e relu2(W1_e W_down xs)); plus a shared expert; relu2(h) = max(0, 16 tanh(h/16))^2
// The state of a slot: the GDP states and convolution tails in QFN's buffers (a step with drafts writes the state after
// each of them); a KV page holds each attention block's K, V and index keys of its 128 positions (and the MTP layer's).
// MTP (the package's mtp manifest, on the last GPU): a single-stream block over x = W_eh [RMSNorm(E[next]; enorm) |
// RMSNorm(h; hnorm)], h the head's read (its norm included) of the row: sparse MQA with its own KV cache and indexer, then
// the latent MoE of RMSNorm(x; short) (512 experts, every one resident) plus the shared expert of RMSNorm(x + a; ffn);
// out = RMSNorm(x + a + moe; norm), the draft the lm head's argmax of it. A chain's further level runs the block on out
// and its draft's embedding, a position on.
#include "qfn.h"
#include "m5n_ops.h"
#include "../model/mistral-5-nano.h"

namespace m5n {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, DL>;   // (blocks without a MoE: none); bundles [up | down], in the latent

inline int &TMAX = step_tokens, &LMAX = step_rows;   // tokens, logit rows a step
constexpr int QC = 32;                // indexer queries a pass (its score rows)
inline int& CTX = context_tokens;
constexpr int GC = GQ + GKW + GVW;    // GDP convolution channels: q | k | v
constexpr size_t GS = (size_t)GH * GK * GV;   // a GDP layer's state

// One wave's view of one pipeline stage, as glm::Model's: blocks l0 .. l1 - 1 on one GPU
struct Model {
    struct Layer {
        Wt attn_norm, ffn_norm, short_norm;
        Wt ar, aw, ak, fr, fw, fk, sr;          // the wide residual's logits: the mixer's read, write, retention; the FFN's; the shortcut's read
        Wt wq, wk, wv, cq, ck, cv, wa, wb, alog, dtb, wg, onorm;   // GDP: q, k, v, their convolutions, the decay's and beta's
                                                                    // projections, A_log, dt_bias, the output gate and norm
        Wt q, k, v;                             // MQA
        Wt iqn_w, iqn_b, iq, ik, ikn_w, ikn_b;  // the indexer: q's LayerNorm and projection, keys and their LayerNorm
        float* iw = nullptr;                    // its head weights, scaled by 1 / sqrt(512) (f32 [4][D] on this GPU)
        Wt wo;                                  // the mixer's output
        Edit mix_edit, ffn_edit;                // the abliteration's edits of it and of the FFN's output (the shared expert's and
                                                // the latent's projection up, or a dense block's down)
        Wt up, down;                            // a dense block's FFN
        Wt router, bias, ldown, lnorm, lup;     // routing, its selection bias, the latent's projections and norm
        Wt sh_up, sh_down;                      // shared expert
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int nslot = 1;
    int npage = 32;

    // hyperparameters
    float eps = 1e-5f, leps = 1e-6f;   // RMSNorm, the indexer's LayerNorms
    float clamp = 16, rscale = 3.16f;  // relu2's tanh scale, routing weight scale

    Layer L[NL];
    Wt out_norm, out, out_read;
    float mixc[NR] = {};   // the head's read's gates, sigmoid(output_read): Residual view's rows (mix)

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* R;                 // the residual: 3 streams of D a token
    float *x, *y, *ygdp, *xs; // a sublayer's input and output (attn / GDP), the shortcut read
    float *gq, *gk, *gv, *ga, *gb, *gz, *go;   // GDP: q, k, v, the decay's and beta's logits, the gate, the output
    bool gdp_alias = false;   // GDP mixer aliases x onto gk[0..T2*D); wa/wb read x before wq..wg overwrite gk
    float *q, *kk, *vv;       // MQA
    float *xn, *iq, *iwt, *ikb, *isc;   // the indexer: the LayerNorm-ed input, q, head weights, keys, score rows (QC of the context)
    int* sel;                 // each query's positions (ITOP)
    float *o, *part;          // the heads' outputs, the attention's split sums
    float* half;              // scratch for a bf16 residual crossing a stage boundary (T DR halves)
    float* lg;                // router logits
    int* ids;
    float* wts;
    int *pos, *ppos, *ng, *gslot, *goff, *rows, *tiles, *nmiss;
    int* rslot;               // a step longer than MOE_T: the slot map its routing saw
    // and its resident experts in lots of am() rows (m5n_lot_plan): per chunk counts, the experts' first rows, per lot
    // its groups (lng, lgs, loff), the rows in all
    int *lcnt = nullptr, *lgb = nullptr, *lng = nullptr, *lgs = nullptr, *loff = nullptr, *lrn = nullptr;
    static size_t nlot() { return (a2() + am() - 1) / am(); }
    float *xf, *hg, *ys;      // the FFN input, the shared expert's (a dense block's) hidden rows and output
    float *zl, *yg, *rn, *yl; // the latent: the experts' input, the resident experts' sum, its norm, its projection up
    float *gu, *yd;           // the resident experts' up rows (relu2 in place), output rows
    float *Rg, *xh;           // the head's rows

    // the prefill's expert stream (expert_policy hybrid): a step's misses with many rows go to the GPU XRB at a time
    // through the XRH parts of a ring, not to the CPU (xr_bytes: a ring slot, 0: no stream)
    static constexpr int XRB = 8, XRH = 4;
    static inline size_t xr_bytes = 0;
    uint8_t* xrd = nullptr;   // the ring: XRH parts of XRB slots
    int* xrmap = nullptr;     // per part: expert -> its ring slot or -1
    int* xnmiss = nullptr;    // a pass's or a batch's plan's misses (the step's stay in nmiss)
    float* xyg = nullptr;     // a batch's sum, added to yg
    uint8_t* xrh = nullptr;   // the ring's pinned host staging (4096-aligned slots)
    int* xrmh = nullptr;      // and its slot maps
    // a batch planned on the CPU (its rows fit a pass): per part XPN ints, [ng][gslot: nb][off: nb + 1][rows: A][tok: nu]
    // [start: nu + 1][(assignment, row): A]; and a long step's latent quantized once a layer (by its first resident lot,
    // and again by its first batch planned on the CPU)
    static size_t xpn() { return 2 + 2 * (size_t)XRB + 3 * am() + 2 * (TMAX + 2); }
    int* xpd = nullptr;       // per part: the plan
    int* xph = nullptr;       // and its pinned staging
    CuAct xq{};
    float* logits = nullptr;
    Meta* md;
    CuAct act{};

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements), as glm::Model's
    void* S = nullptr;       // GDP states [buffer][layer][head][k 128][v 64], format sfmt
    float* ctail = nullptr;  // convolution tails [buffer][layer][3][q | k | v]
    void* kvp = nullptr;     // [layer][page][M5N_PAGE], format kvt
    int kvt = KV_F16;
    int sfmt = 2;
    int n2 = 0;                                                  // slots with more than one state buffer
    int nbuf = std::max(qfn::mtp_depth, qfn::copy_depth) + 1;    // a chain slot's buffers
    int nc() const { return std::min(n2, qfn::mtp_chain); }
    size_t sS = 0, sC = 0;   // per state buffer: GDP states, convolution tails
    vector<int> dvoc;
    int sbytes() const { return sfmt ? 2 : 4; }

    // ---- the MTP layer (last stage): weights, its KV cache (in the same page numbers), workspace, staging
    struct Mtp {
        Layer b;                     // its block: attention, indexer, router, latent, shared expert, norms
        Wt enorm, hnorm, eh, norm;   // the input's norms and projection, the output's norm
        Wt up, down;                 // the routed experts, all of them ([expert][rows][K])
    };
    bool has_mtp = false;
    Mtp mtp;
    int depth = qfn::mtp_depth;          // its chain's levels at most
    void* Km = nullptr;                  // its KV pages (M5N_PAGE each), npage and the chain's trash page
    int trash = -1;
    const uint8_t* embq = nullptr;       // the chain's drafts' embeddings: token_embd's Q8_0 rows in mapped host memory
    float *me = nullptr, *mx = nullptr;  // its rows' next tokens' embeddings, their block input
    float *mh = nullptr, *mo = nullptr;  // the draft rows' block input, output (normed: the next level's hidden)
    int* mrow = nullptr;                 // per MTP row: its row of R
    int* dids = nullptr;                 // the drafts, [level][LMAX]
    float *dprob = nullptr, *amx = nullptr;   // their draft-head probabilities, the argmax's scratch
    int* dslot_all = nullptr;            // expert -> slot, the identity (every expert resident)
    Meta *mm = nullptr, *mq = nullptr;   // the MTP rows' metadata, the draft rows' of each level
    Meta *hmm = nullptr, *hmq = nullptr; // their host staging, and mrow's, the embeddings', the drafts'
    int *hmrow = nullptr, *hdids = nullptr;
    float *hme = nullptr, *hdprob = nullptr;
    int mtp_rows = 0, mtp_drafts = 0;    // MTP rows and draft rows of the current step (set by its CPU job)
    int mtp_levels = 1;                  // and its chain's levels (1: no chain, no segment's would be verified)
    int mtp_key() const { return 65536 + (mtp_levels > 1) * 1024 + mtp_drafts; }   // its graph
    bool mtp_on() const { return has_mtp && l1 == NL; }

    // ---- pinned host staging
    float* hR;    // the residual: the embedding, or the previous stage's
    float* hxf;   // the CPU experts' input rows (the latent)
    float* hyr;   // their sum (mapped: the combine reads it)
    float* hlogits = nullptr;
    float* hmind = nullptr;   // the followed sequence's last rows of the residual for g_mind (last stage, Residual view)
    float* hwts;
    int *hids, *hpos;
    Meta* hm;

    int graph_max = 16;
    GraphCache graphs;
    bool stage = false;   // some MoE layer on this stage has non-resident experts (pre_route stages CPU input for T <= HOST_T)

    static constexpr int ER = 16;                      // embedding rows per work item
    static constexpr int HOST_T = 16;                  // steps up to this long stage the CPU leg's input in pre_route()
    static constexpr int MMA_T = 64;                   // tokens a step from which the experts run on the tensor cores
    static size_t a2() { return (size_t)(TMAX + 2) * TOPK; }   // routing entries per layer
    static constexpr int MOE_T = 1024;                 // tokens a pass of the GPU's experts (a longer step's in several)
    static size_t am() { return (size_t)(std::min(TMAX, MOE_T) + 2) * TOPK; }   // the rows of a pass
    static_assert((MTX + MOE_T - 1) / MOE_T <= M5N_NLOT_MAX, "a step's resident lots (nlot)");
    static constexpr int RC = 8;                       // the CPU sum in RC column chunks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {}

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    // the state's strides
    void sizes() {
        const size_t ng = gdp_before(l1) - gdp_before(l0);
        sS = ng * GS;
        sC = ng * 3 * GC;
    }

    int natt() const { return attn_before(l1) - attn_before(l0); }
    int ngdp() const { return gdp_before(l1) - gdp_before(l0); }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t nb = sbuf_first(nslot, n2, nc(), nbuf);   // state buffers
        S = dv(sS * nb * sbytes() / 4 + 1, "GDP recurrent state");
        ctail = dv(sC * nb + 1, "Convolution tails");
        kvp = dv(((size_t)natt() * npage * M5N_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "KV cache: K, V and index keys");
        if (mtp_on()) {
            Km = dv(((size_t)(npage + 1) * M5N_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "MTP KV cache");
            trash = npage;
        }
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sfmt = w0.sfmt;
        n2 = w0.n2;
        nbuf = w0.nbuf;
        sizes();
        S = w0.S;
        ctail = w0.ctail;
        kvp = w0.kvp;
        Km = w0.Km;
        trash = w0.trash;
        embq = w0.embq;
    }

    size_t state_bytes() {
        size_t n = 0;
        state_buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (1u << 20);
    }

    template <class F> void buffers(F dv) {
        const size_t T2 = TMAX + 2;
        const size_t A2 = a2();
        const size_t AM = am();
        const bool mtp_sep = mtp_on();

        // live across a layer's jobs (or read by a K_COPY download meanwhile)
        R = dv(T2 * DR, "workspace: R");
        zl = dv(T2 * DL, "workspace: latent");
        if (mtp_sep) {
            ys = dv(T2 * D, "workspace: ys");
            yg = dv(T2 * DL, "workspace: yg");
            y = dv(T2 * D, "workspace: y");
            xf = dv(T2 * D, "workspace: xf");
            yl = dv(T2 * D, "workspace: latent up");
        }
        if (l1 == NL) {
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        // one scratch arena of 256-byte-aligned parts, aliased by jobs that never overlap: the stage boundary's half,
        // pre_route, the GDP mixer, the attention mixer, route, the experts (gu = yd, ppos, xyg), combine, the head
        gdp_alias = !mtp_sep && gdp_q32();
        size_t scratch_n = 0;
        auto place_scratch = [&](float* base) {
            size_t off = 0;
            auto reset = [&] { off = 0; };
            auto take = [&](size_t n) -> float* {
                const size_t cur = off;
                off += (n + 63) & ~(size_t)63;   // 256-byte aligned sub-buffers
                if (off > scratch_n)
                    scratch_n = off;
                return base ? base + cur : nullptr;
            };

            // the stage boundary's half buffer (several GPUs, between blocks)
            reset();
            half = take(T2 * DR / 2);

            // pre_route
            reset();
            xs = take(T2 * D);
            lg = take(T2 * NE);

            // the GDP mixer (with gdp_alias: wa/wb run first so x dies and aliases gk[0..T2*D), go = T2*GO also holds conv halo)
            reset();
            if (gdp_alias) {
                gk = take(T2 * GKW);
                x = gk;
                gq = take(T2 * GQ);
                gv = take(T2 * GVW);
                ga = take(T2 * GH);
                gb = take(T2 * GH * GN);
                gz = take(T2 * GO);
                go = take(T2 * GO);
                ygdp = gq;
            } else {
                x = take(T2 * D);
                if (ngdp()) {
                    gq = take(T2 * GQ);
                    gk = take(T2 * GKW);
                    gv = take(T2 * GVW);
                    ga = take(T2 * GH);
                    gb = take(T2 * GH * GN);
                    gz = take(T2 * GO);
                    go = x;
                    ygdp = mtp_sep ? y : gq;
                }
            }

            // the attention mixer (y = x without a separate MTP workspace: x is dead after the iw GEMV, before wo writes y)
            reset();
            x = take(T2 * D);
            if (!mtp_sep)
                y = x;
            if (natt() || mtp_sep) {
                q = take(T2 * AH * AD);
                kk = take(T2 * AD);
                vv = take(T2 * AD);
                xn = take(T2 * D);
                iq = take(T2 * IH * ID);
                iwt = take(T2 * IH);
                ikb = take(T2 * ID);
                isc = take((size_t)QC * CTX);
                sel = (int*)take(T2 * ITOP);
                o = take(T2 * AH * AD);
                part = take(M5N_PART);
            }

            // the FFN's part (route, experts, combine); without a separate MTP workspace ys and yg live across the three
            reset();
            if (!mtp_sep) {
                ys = take(T2 * D);
                yg = take(T2 * DL);
            }
            const size_t ffn_base = off;

            // route (a dense FFN or the shared expert; xf dies at up, before down writes ys)
            off = ffn_base;
            if (!mtp_sep)
                xf = ys;
            hg = take(T2 * std::max(DFF, FF));

            // the experts (relu2 in place; yd = gu: written after cu_quant read gu; ppos, not pos, which a download reads)
            off = ffn_base;
            gu = take(AM * FF);
            yd = gu;
            ppos = (int*)take(A2);   // a stream batch's plan over the whole step
            if (xr_bytes)
                xyg = take(T2 * DL);

            // combine
            off = ffn_base;
            rn = take(T2 * DL);
            if (!mtp_sep)
                yl = take(T2 * D);

            // the head (after the last block's combine; copied out before sampling and the MTP layer)
            if (l1 == NL) {
                reset();
                logits = take((LMAX + 2) * (size_t)NV);
                Rg = take(LMAX * (size_t)DR);
                xh = take(LMAX * (size_t)D);
                csel = (uint32_t*)take(LMAX * 3);
                cval = take(LMAX * CCAP);
                cidx = (int*)take(LMAX * CCAP);
                ccnt = (int*)take(LMAX);
            }
        };
        place_scratch(nullptr);
        float* scratch = dv(scratch_n, "workspace: scratch");
        place_scratch(scratch);

        // the widest quantized input: a token's (its experts' hidden rows, of a pass of the experts at most MOE_T tokens)
        const size_t AQN = std::max(T2 * std::max({ AH * AD, GKW, DFF }), AM * FF);
        const bool need_m = needs_act_m();
        act.q = (int8_t*)dv(AQN / 4, "workspace: act.q");
        act.s = dv(AQN / 32, "workspace: act.s");
        act.m = need_m ? dv(AQN / 16, "workspace: act.m") : nullptr;
        wts = dv(A2, "workspace: wts");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        tiles = (int*)dv(cu_mma_tiles_ints(NE, AM), "workspace: tiles");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        nmiss = (int*)dv(1, "workspace: nmiss");
        xnmiss = (int*)dv(1, "workspace: xnmiss");
        rslot = (int*)dv(NE, "workspace: rslot");
        if (TMAX > MOE_T || xr_bytes) {   // a long step's latent quantized once (its resident lots and stream batches), the lots' plan
            xq.q = (int8_t*)dv(T2 * DL / 4, "workspace: xq");
            xq.s = dv(T2 * DL / 32, "workspace: xq");
            xq.m = need_m ? dv(T2 * DL / 16, "workspace: xq") : nullptr;
            lcnt = (int*)dv((T2 + M5N_LOT_TOKENS - 1) / M5N_LOT_TOKENS * NE, "workspace: lots");
            lgb = (int*)dv(NE, "workspace: lots");
            lng = (int*)dv(nlot(), "workspace: lots");
            lgs = (int*)dv(nlot() * NE, "workspace: lots");
            loff = (int*)dv(nlot() * (NE + 1), "workspace: lots");
            lrn = (int*)dv(1, "workspace: lots");
        }
        if (xr_bytes) {
            xrd = (uint8_t*)dv(XRH * XRB * xr_bytes / 4, "Expert stream ring");
            xrmap = (int*)dv(XRH * NE, "Expert stream ring");
            xpd = (int*)dv(XRH * xpn(), "Expert stream ring");
        }
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
        for (int l = l0; l < l1; l++)
            if (is_attn(l))
                L[l].iw = dv((size_t)IH * D, "indexer head weights");
        if (mtp_sep) {
            mtp.b.iw = dv((size_t)IH * D, "MTP indexer head weights");
            me = dv(T2 * D, "MTP workspace: me");
            mx = dv(T2 * D, "MTP workspace: mx");
            mh = dv(LMAX * (size_t)D, "MTP workspace: mh");
            mo = dv(LMAX * (size_t)D, "MTP workspace: mo");
            mrow = (int*)dv(T2, "MTP workspace: mrow");
            dids = (int*)dv((size_t)LMAX * depth, "MTP workspace: dids");
            dprob = dv((size_t)LMAX * depth, "MTP workspace: dprob");
            amx = dv((size_t)LMAX * ARGMAX_SCRATCH, "MTP workspace: amx");
            dslot_all = (int*)dv(NE, "MTP workspace: dslot_all");
            mm = (Meta*)dv(sizeof(Meta) / 4, "MTP workspace: mm");
            mq = (Meta*)dv(sizeof(Meta) / 4 * depth, "MTP workspace: mq");
        }
    }

    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    static size_t pinned_bytes(bool last) {
        const size_t T2 = TMAX + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) + (g_mind.ready ? Mind::STEP * (size_t)DR : 0) +
                                       T2 * (D + 1) + 2 * (size_t)LMAX * qfn::mtp_depth   // (the MTP pass's)
                                 : 0;
        const size_t xr = xr_bytes ? XRH * XRB * xr_bytes + XRH * NE * 4 + 8192 + XRH * xpn() * 4 : 0;   // (the plans' staging)
        return (T2 * (DR + DL * 2 + 3 * TOPK * NL) + head) * 4 + (last ? 2 + qfn::mtp_depth : 1) * sizeof(Meta) + xr + (4u << 20);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("mistral5n.rms_eps");
        leps = (float)m.hpf("mistral5n.indexer.norm_eps");
        rscale = (float)m.hpf("mistral5n.expert_weights_scale");
        clamp = (float)m.hpf("mistral5n.relu2_clamp");

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.ar = w(b + "attn_read");
            lw.aw = w(b + "attn_write");
            lw.ak = w(b + "attn_retain");
            lw.wo = w(b + "attn_output.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.ffn_edit = tc.edit(l, "ffn");
            if (is_attn(l)) {
                lw.q = w(b + "attn_q.weight");
                lw.k = w(b + "attn_k.weight");
                lw.v = w(b + "attn_v.weight");
                lw.iqn_w = w(b + "idx_q_norm.weight");
                lw.iqn_b = w(b + "idx_q_norm.bias");
                lw.iq = w(b + "idx_q.weight");
                lw.ik = w(b + "idx_k.weight");
                lw.ikn_w = w(b + "idx_k_norm.weight");
                lw.ikn_b = w(b + "idx_k_norm.bias");
            } else {
                lw.wq = w(b + "gdp_q.weight");
                lw.wk = w(b + "gdp_k.weight");
                lw.wv = w(b + "gdp_v.weight");
                lw.cq = w(b + "gdp_q_conv.weight");
                lw.ck = w(b + "gdp_k_conv.weight");
                lw.cv = w(b + "gdp_v_conv.weight");
                lw.wa = w(b + "gdp_decay.weight");
                lw.wb = w(b + "gdp_beta.weight");
                lw.alog = w(b + "gdp_a_log");
                lw.dtb = w(b + "gdp_dt_bias");
                lw.wg = w(b + "gdp_gate.weight");
                lw.onorm = w(b + "gdp_norm.weight");
            }
            if (FFNS[l] != '.') {
                lw.ffn_norm = w(b + "ffn_norm.weight");
                lw.fr = w(b + "ffn_read");
                lw.fw = w(b + "ffn_write");
                lw.fk = w(b + "ffn_retain");
            }
            if (is_dense(l)) {
                lw.up = w(b + "ffn_up.weight");
                lw.down = w(b + "ffn_down.weight");
            } else if (is_moe(l)) {
                lw.short_norm = w(b + "ffn_short_norm.weight");
                lw.sr = w(b + "ffn_short_read");
                lw.router = w(b + "ffn_gate_inp.weight");
                lw.bias = w(b + "exp_probs_b.bias");
                lw.ldown = w(b + "ffn_latent_down.weight");
                lw.lnorm = w(b + "ffn_latent_norm.weight");
                lw.lup = w(b + "ffn_latent_up.weight");
                lw.sh_up = w(b + "ffn_up_shexp.weight");
                lw.sh_down = w(b + "ffn_down_shexp.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out_read = w("output_read");
            out = w("output.weight");
            float r[NR];
            m.get("output_read").read(0, sizeof r, r);
            for (int s = 0; s < NR; s++)
                mixc[s] = 1 / (1 + std::exp(-r[s]));
        }

        // the MTP layer's weights (its manifest, joined to the model's: its experts with the dense weights, TensorCache::nextn)
        has_mtp = mtp_on() && m.find("mtp.eh_proj.weight");
        if (has_mtp) {
            const string b = "mtp.blk.0.";
            Layer& lw = mtp.b;
            mtp.enorm = w("mtp.enorm.weight");
            mtp.hnorm = w("mtp.hnorm.weight");
            mtp.eh = w("mtp.eh_proj.weight");
            mtp.norm = w("mtp.norm.weight");
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.q = w(b + "attn_q.weight");
            lw.k = w(b + "attn_k.weight");
            lw.v = w(b + "attn_v.weight");
            lw.wo = w(b + "attn_output.weight");
            lw.iqn_w = w(b + "idx_q_norm.weight");
            lw.iqn_b = w(b + "idx_q_norm.bias");
            lw.iq = w(b + "idx_q.weight");
            lw.ik = w(b + "idx_k.weight");
            lw.ikn_w = w(b + "idx_k_norm.weight");
            lw.ikn_b = w(b + "idx_k_norm.bias");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.short_norm = w(b + "ffn_short_norm.weight");
            lw.router = w(b + "ffn_gate_inp.weight");
            lw.bias = w(b + "exp_probs_b.bias");
            lw.ldown = w(b + "ffn_latent_down.weight");
            lw.lnorm = w(b + "ffn_latent_norm.weight");
            lw.lup = w(b + "ffn_latent_up.weight");
            lw.sh_up = w(b + "ffn_up_shexp.weight");
            lw.sh_down = w(b + "ffn_down_shexp.weight");
            mtp.up = w(b + "ffn_up_exps.weight");
            mtp.down = w(b + "ffn_down_exps.weight");
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));
        if (has_mtp && depth > 1 && !share) {   // the chain's draft embeddings: token_embd as it is (Q8_0), the GPU reads a row a draft
            const Tensor& te = m.get("token_embd.weight");
            void* p = nullptr;
            CK(cudaHostAlloc(&p, te.size + 16, cudaHostAllocPortable | cudaHostAllocMapped));
            if (te.type != fb::T_Q8_0 || te.ne[0] != D || !te.read(0, te.size, p)) {
                fprintf(stderr, "MTP: token_embd is not a Q8_0 table of %d-wide rows\n", D);
                exit(1);
            }
            embq = (const uint8_t*)p;
        }

        // the indexer's head weights, scaled by 1 / sqrt(heads * head size) once
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        auto head_weights = [&](const string& name, float* iw) {
            vector<float> h((size_t)IH * D);
            m.get(name).read(0, h.size() * 4, h.data());
            for (float& v : h)
                v /= std::sqrt((float)(IH * ID));
            CK(cudaMemcpy(iw, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        };
        for (int l = l0; l < l1; l++)
            if (is_attn(l))
                head_weights("blk." + to_string(l) + ".idx_w.weight", L[l].iw);
        if (has_mtp) {
            head_weights("mtp.blk.0.idx_w.weight", mtp.b.iw);
            vector<int> id(NE);
            for (int i = 0; i < NE; i++)
                id[i] = i;
            CK(cudaMemcpy(dslot_all, id.data(), NE * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaSetDevice(d0));

        const size_t T2 = TMAX + 2;
        auto hp = [&](size_t n, const char* label) {
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hR = hp(T2 * DR, "staging: hR");
        hxf = hp(T2 * DL, "staging: hxf");
        hyr = hp(T2 * DL, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
            if (g_mind.ready)
                hmind = hp(Mind::STEP * (size_t)DR, "staging: Residual view");
        }
        const size_t A2 = a2();
        hwts = hp(A2 * NL, "staging: hwts");
        hids = (int*)hp(A2 * NL, "staging: hids");
        hpos = (int*)hp(A2 * NL, "staging: hpos");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
        stage = any_leg();
        if (xr_bytes) {
            xrh = pinned->alloc(XRH * XRB * xr_bytes, "staging: expert stream ring", 4096);
            if (!xrh) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }
            xrmh = (int*)hp(XRH * NE, "staging: expert stream ring");
            xph = (int*)hp(XRH * xpn(), "staging: expert stream ring");
        }
        if (has_mtp) {
            hmm = (Meta*)hp(sizeof(Meta) / 4, "staging: MTP meta");
            hmq = (Meta*)hp(sizeof(Meta) / 4 * depth, "staging: MTP meta");
            hmrow = (int*)hp(T2, "staging: MTP rows");
            hme = hp(T2 * D, "staging: MTP embeddings");
            hdids = (int*)hp((size_t)LMAX * depth, "staging: drafts");
            hdprob = hp((size_t)LMAX * depth, "staging: drafts");
        }
    }

    // zero a slot's recurrent state, every buffer of a drafting slot (the KV pages need no reset: attention reads only
    // positions written before)
    void reset(int slot, cudaStream_t st) {
        const size_t b = sbuf_first(slot, n2, nc(), nbuf), n = sbuf_count(slot, n2, nc(), nbuf);
        if (sS)
            CK(cudaMemsetAsync((uint8_t*)S + b * sS * sbytes(), 0, n * sS * sbytes(), st));
        if (sC)
            CK(cudaMemsetAsync(ctail + b * sC, 0, n * sC * 4, st));
    }

    // ---- CUDA graphs: keys block * 8 + job (0 mixer, 1 route, 2 experts, 3 combine, 4 pre_route; a coalesced decode
    // step's 5 gpu_leg, 6 the bridge before it, NL * 8 + 5 the last bridge), the head NL * 8 (6: with sampling
    // candidates), the MTP pass mtp_key()

    void clear_graphs() { graphs.clear(); }

    bool staged(int T) const { return stage && T <= HOST_T; }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key >= 65536 ? 65536 : key % 1024);
    }

    bool has_leg(int l) const { return is_moe(l) && (int)xc->L[l].ex.size() < NE; }
    bool any_leg() const {
        for (int l = l0; l < l1; l++)
            if (has_leg(l))
                return true;
        return false;
    }

    // a coalesced decode step (one stage, graphed, no prefill beside it): a graph from a MoE block's mixer to its
    // resident experts when it has a CPU leg (gpu_leg), and one from its combine to the next such block (bridge)
    void gpu_leg(int l, int T, cudaStream_t st) {
        mixer(l, T, st);
        route(l, T, st);
        if (!xc->L[l].ex.empty())
            moe(l, T, st);
    }

    void bridge(int prev_leg, int next_leg, int T, cudaStream_t st) {
        if (prev_leg >= 0)
            combine(prev_leg, T, st);
        for (int l = prev_leg + 1; l < next_leg; l++) {
            if (is_moe(l)) {   // all NE experts resident (!has_leg(l))
                pre_route(l, T, st, false);
                mixer(l, T, st);
                route(l, T, st);
                if (!xc->L[l].ex.empty())
                    moe(l, T, st);
                combine(l, T, st);
            } else {
                mixer(l, T, st);
                if (FFNS[l] != '.') {
                    route(l, T, st);
                    combine(l, T, st);
                }
            }
        }
        if (next_leg < l1)
            pre_route(next_leg, T, st, staged(T));
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        stage = any_leg();   // (the residency may have changed since: a drain)
        if (l0 == 0 && l1 == NL && (staged(T) || !stage)) {
            int prev_leg = -1;
            for (int l = 0; l < NL; l++) {
                if (!has_leg(l))
                    continue;
                run(l * 8 + 6, T, st, [&, prev_leg, l](cudaStream_t q) { bridge(prev_leg, l, T, q); });
                run(l * 8 + 5, T, st, [&, l](cudaStream_t q) { gpu_leg(l, T, q); });
                prev_leg = l;
            }
            run(NL * 8 + 5, T, st, [&, prev_leg](cudaStream_t q) { bridge(prev_leg, NL, T, q); });
        } else {
            for (int l = l0; l < l1; l++) {
                if (is_moe(l))
                    run(l * 8 + 4, T, st, [&](cudaStream_t q) { pre_route(l, T, q, staged(T)); });
                run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
                if (FFNS[l] == '.')
                    continue;
                run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q); });
                run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
                if (!xc->L[l].ex.empty())
                    run(l * 8 + 2, T, st, [&](cudaStream_t q) { moe(l, T, q); });
            }
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }
        if (has_mtp) {
            mtp_rows = T;
            for (mtp_levels = depth; mtp_levels >= 1; mtp_levels = mtp_levels > 1 ? 1 : 0)   // with the chain, without
                for (mtp_drafts = std::min({ T, n2, mtp_levels > 1 ? qfn::mtp_chain : LMAX }); mtp_drafts >= (mtp_levels > 1 ? 1 : 0);
                     mtp_drafts--)
                    run(mtp_key(), T, st, [&](cudaStream_t q) { mtp_layer(q); });
            mtp_rows = mtp_drafts = 0;
            mtp_levels = 1;
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    static bool is_fl(int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; }
    static bool can_q32(const Wt& wt) { return !is_fl(wt.type) && cu_act(wt.type) == (32 << 8); }

    // true when every GDP layer's q/k/v/gate use Q32 quantization and wa/wb are float (x dies after wa/wb, aliasing gk)
    bool gdp_q32() const {
        for (int l = l0; l < l1; l++) {
            if (is_attn(l))
                continue;
            const string b = "blk." + to_string(l) + ".";
            for (const char* s : { "gdp_q.weight", "gdp_k.weight", "gdp_v.weight", "gdp_gate.weight" }) {
                const Tensor* ts = tc.model.find(b + s);
                if (!ts || is_fl(ts->type) || cu_act(ts->type) != (32 << 8))
                    return false;
            }
            for (const char* s : { "gdp_decay.weight", "gdp_beta.weight" }) {
                const Tensor* ts = tc.model.find(b + s);
                if (!ts || !is_fl(ts->type))
                    return false;
            }
        }
        return ngdp() > 0;
    }

    // formats with asymmetric mins (Q4_K, Q4_1, ...) or Blackwell FP4 use act.m; Q8_0 + MXFP4 never touch it
    bool needs_act_m() const {
        for (const auto& [name, ts] : tc.model.t) {
            if (is_fl(ts.type))
                continue;
            const int a = cu_act(ts.type);
            if ((a >= 0 && (a & 0xff)) || ts.type == fb::T_NVFP4)
                return true;
        }
        return false;
    }

    // Y[M][N] = X[M][K] W^T, as glm::Model::gemm; quantized: act already holds X quantized for wt (cu_act == 32<<8)
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr, bool quantized = false) {
        if (wt.type == fb::T_BF16 && M <= (wt.K < 1024 ? 8 : 4) && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (is_fl(wt.type)) {
            const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
            if (wt.K < 1024 ? M > 8 : M > 16 && wt.N > 32 && wt.N * M > 12000)
                op_gemmf(wt.p, ft, X, Y, M, wt.N, wt.K, 1, st);
            else
                op_gemvf(wt.p, ft, X, Y, M, wt.N, wt.K, st, 1024);
            return;
        }

        if (!quantized && (!prev || is_fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type)))
            cu_quant(wt.type, X, M, wt.K, act);   // every K is a multiple of 256
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    // up to 4 matrices over the same X: fuses Q8_0 decode GEMVs into one launch, else falls back to gemm(..., prev)
    void gemm_multi(const Wt* const* wts, float* const* ys, int nw, const float* X, int M, cudaStream_t st, bool quantized = false) {
        if (M <= 4 && nw >= 2 && nw <= 4) {
            const int t = wts[0]->type, K = wts[0]->K;
            const size_t ld = wts[0]->ld;
            CuMats ms{};
            bool ok = t == fb::T_Q8_0 && K != 768;
            for (int i = 0; i < nw && ok; i++) {
                ok &= wts[i]->type == t && wts[i]->K == K && wts[i]->ld == ld && wts[i]->N % 4 == 0;
                ms.W[i] = (const uint8_t*)wts[i]->p;
                ms.C[i] = ys[i];
                ms.N[i] = wts[i]->N;
            }
            if (ok) {
                if (!quantized)
                    cu_quant(t, X, M, K, act);
                if (cu_gemv_multi(t, ms, ld, act, M, K))
                    return;
            }
        }
        for (int i = 0; i < nw; i++)
            gemm(*wts[i], X, ys[i], M, st, i ? wts[i - 1] : nullptr, !i && quantized);
    }

    static const float* fp(const Wt& t) { return (const float*)t.p; }

    // block l's shortcut MoE routing and latent input ahead of the mixer (reads R before mixer's write); host: also
    // stage the CPU leg's input into mapped host memory (staged(T))
    void pre_route(int l, int T, cudaStream_t st, bool host = false) {
        Layer& lw = L[l];
        const bool qr = can_q32(lw.router), ql = can_q32(lw.ldown) && (is_fl(lw.router.type) || qr);
        if (qr || ql)
            m5n_read_quant(R, fp(lw.sr), fp(lw.short_norm), eps, qr && ql ? nullptr : xs, act.q, act.s, T, st);
        else
            m5n_read(R, fp(lw.sr), fp(lw.short_norm), eps, xs, T, st);
        // the router on xs and ldown on act's quantized rows share nothing: two branches
        const bool fork = !qr && ql && T <= MOE_T;
        if (fork)
            cu_mark(CU_FORK);
        if (T <= 8 && lw.router.type == fb::T_F32 && lw.router.K == D)
            m5n_gemvf2(fp(lw.router), lw.router.N, lg, nullptr, 0, nullptr, xs, T, D, st);
        else
            gemm(lw.router, xs, lg, T, st, nullptr, qr);
        const int* sl = xc->L[l].dslot;
        if (T > MOE_T) {   // the passes' plans by the map this routing saw (a promotion may patch it meanwhile)
            CK(cudaMemcpyAsync(rslot, sl, NE * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemsetAsync(nmiss, 0, 4, st));
            m5n_route_mark(lg, fp(lw.bias), rscale, T, ids, wts, rslot, pos, nmiss, st);
        } else {
            m5n_route(lg, fp(lw.bias), rscale, T, ids, wts, sl, ng, gslot, goff, rows, pos, nmiss, st);
        }
        if (fork)
            cu_mark(CU_BRANCH);
        gemm(lw.ldown, xs, zl, T, st, nullptr, ql);
        if (fork)
            cu_mark(CU_JOIN);
        if (host) {
            const size_t o = l * a2();
            const int A = T * TOPK;
            op_copies({ { hids + o, hwts + o, hpos + o, hxf }, { ids, wts, pos, zl }, { A, A, A, T * DL } }, st);
        }
    }

    // block l's mixer between its read and write
    // icap: past the step's last position (0: unknown); attention's indexer passes take as many queries as its score rows
    // hold at that stride
    void mixer(int l, int T, cudaStream_t st, int icap = 0) {
        Layer& lw = L[l];
        const bool qx = is_attn(l) ? can_q32(lw.q) : can_q32(lw.wq);
        if (qx)
            m5n_read_quant(R, fp(lw.ar), fp(lw.attn_norm), eps, x, act.q, act.s, T, st);
        else
            m5n_read(R, fp(lw.ar), fp(lw.attn_norm), eps, x, T, st);
        if (is_attn(l))
            attention(l, T, st, qx, icap);
        else
            gdp(l, T, st, qx);
        m5n_write(R, is_attn(l) ? y : ygdp, nullptr, fp(lw.aw), fp(lw.ak), T, st);
    }

    void gdp(int l, int T, cudaStream_t st, bool xq = false) {
        Layer& lw = L[l];
        const int gi = gdp_before(l) - gdp_before(l0);   // this stage's GDP layer
        float* tail = ctail + (size_t)gi * 3 * GC;
        void* Sl = (uint8_t*)S + (size_t)gi * GS * sbytes();
        const Wt* gw[4] = { &lw.wq, &lw.wk, &lw.wv, &lw.wg };
        float* gy[4] = { gq, gk, gv, gz };
        auto run_ab = [&] {
            if (T <= 8 && lw.wa.type == fb::T_F32 && lw.wb.type == fb::T_F32 && lw.wa.K == D && lw.wb.K == D) {
                m5n_gemvf2(fp(lw.wa), lw.wa.N, ga, fp(lw.wb), lw.wb.N, gb, x, T, D, st);
            } else {
                gemm(lw.wa, x, ga, T, st);
                gemm(lw.wb, x, gb, T, st);
            }
        };
        if (gdp_alias) {   // wa/wb finish reading x before wq..wg read act.q/s and overwrite gk
            run_ab();
            gemm_multi(gw, gy, 4, nullptr, T, st, true);
        } else {
            const bool fork = xq && lw.wq.type == fb::T_Q8_0 && lw.wk.type == fb::T_Q8_0 && lw.wv.type == fb::T_Q8_0 &&
                              lw.wg.type == fb::T_Q8_0 && is_fl(lw.wa.type) && is_fl(lw.wb.type);
            if (fork)
                cu_mark(CU_FORK);
            gemm_multi(gw, gy, 4, x, T, st, xq);
            if (fork)
                cu_mark(CU_BRANCH);
            run_ab();
            if (fork)
                cu_mark(CU_JOIN);
        }
        const bool qwo = can_q32(lw.wo);
        if (T <= HOST_T) {
            m5n_gdp_fused(gq, gk, gv, ga, gb, gz, fp(lw.cq), fp(lw.ck), fp(lw.cv), fp(lw.alog), fp(lw.dtb), fp(lw.onorm), eps, tail, sC, Sl,
                          sfmt, sS, qwo ? nullptr : go, qwo ? act.q : nullptr, qwo ? act.s : nullptr, T, md, st);
            gemm(lw.wo, qwo ? nullptr : go, ygdp, T, st, nullptr, qwo);
        } else {
            if (T >= 64) {
                // go is dead before m5n_gdp and holds at least (TMAX + 2) * GO >= 6 * ceil(T / 64) * GKW for all TMAX >= 256
                m5n_conv_silu_par(gq, tail, sC, fp(lw.cq), go, T, GQ, md, st);
                m5n_conv_silu_par(gk, tail + 3 * GQ, sC, fp(lw.ck), go, T, GKW, md, st);
                op_conv_silu(gv, tail + 3 * (GQ + GKW), sC, fp(lw.cv), T, GVW, md, st);
            } else {
                op_conv_silu(gq, tail, sC, fp(lw.cq), T, GQ, md, st);
                op_conv_silu(gk, tail + 3 * GQ, sC, fp(lw.ck), T, GKW, md, st);
                op_conv_silu(gv, tail + 3 * (GQ + GKW), sC, fp(lw.cv), T, GVW, md, st);
                op_l2heads(gq, T, GQ, GH, GK, st);
                op_l2heads(gk, T, GKW, GH * GN, GK, st);
            }
            m5n_gdp(gq, gk, gv, ga, gb, fp(lw.alog), fp(lw.dtb), Sl, sfmt, sS, go, T, md, st);
            if (qwo) {
                m5n_gate_norm_quant(go, gz, fp(lw.onorm), eps, act.q, act.s, T, st);
                gemm(lw.wo, nullptr, ygdp, T, st, nullptr, true);
            } else {
                m5n_gate_norm(go, gz, fp(lw.onorm), eps, go, T, st);
                gemm(lw.wo, go, ygdp, T, st);
            }
        }
        op_edit(ygdp, D, lw.mix_edit, T, D, st);
    }

    void* pages(int l) const { return (uint8_t*)kvp + (size_t)(attn_before(l) - attn_before(l0)) * npage * M5N_PAGE * kv_bytes(kvt); }

    void attention(int l, int T, cudaStream_t st, bool xq = false, int icap = 0) {
        Layer& lw = L[l];
        void* pg = pages(l);
        const Wt* aw[4] = { &lw.q, &lw.k, &lw.v, &lw.ik };
        float* ay[4] = { q, kk, vv, ikb };
        const bool fork_iw =
            xq && lw.q.type == fb::T_Q8_0 && lw.k.type == fb::T_Q8_0 && lw.v.type == fb::T_Q8_0 && lw.ik.type == fb::T_Q8_0;
        if (fork_iw)
            cu_mark(CU_FORK);
        gemm_multi(aw, ay, 4, x, T, st, xq);
        if (fork_iw)
            cu_mark(CU_BRANCH);
        if (T <= 8)
            m5n_gemvf2(lw.iw, IH, iwt, nullptr, 0, nullptr, x, T, D, st);
        else
            op_gemvf(lw.iw, 0, x, iwt, T, IH, D, st, 1024);
        if (fork_iw)
            cu_mark(CU_JOIN);

        // kv_put and iq projection are disjoint once gemm_multi is done with act.q/s
        cu_mark(CU_FORK);
        m5n_layernorm(ikb, fp(lw.ikn_w), fp(lw.ikn_b), ikb, T, ID, leps, st);
        m5n_kv_put(kk, vv, ikb, pg, kvt, T, md, st);
        cu_mark(CU_BRANCH);
        // the indexer's picks of the queries past 2048 positions
        if (can_q32(lw.iq)) {
            m5n_layernorm_quant(x, fp(lw.iqn_w), fp(lw.iqn_b), act.q, act.s, T, D, leps, st);
            gemm(lw.iq, nullptr, iq, T, st, nullptr, true);
        } else {
            m5n_layernorm(x, fp(lw.iqn_w), fp(lw.iqn_b), xn, T, D, leps, st);
            gemm(lw.iq, xn, iq, T, st);
        }
        cu_mark(CU_JOIN);
        // a step past the graphs (T > graph_max) knows its last position: score rows of icap, QC * CTX / icap queries a pass
        const int cap = T > graph_max && icap > 0 && icap < CTX ? icap : CTX, qc = std::max(QC, (int)((size_t)QC * CTX / cap));
        for (int t0 = 0; t0 < T; t0 += qc) {
            const int nq = std::min(qc, T - t0);
            m5n_idx_score(iq, iwt, pg, kvt, isc, cap, t0, nq, md, st);
            m5n_idx_top(isc, cap, sel, t0, nq, md, st);
        }

        m5n_attn(q, pg, sel, kvt, o, part, T, md, st);
        gemm(lw.wo, o, y, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    // block l's FFN read and dense FFN / shared expert (MoE routing and latent input already ran in pre_route())
    void route(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        if (FFNS[l] == '.')
            return;
        const Wt& up = is_dense(l) ? lw.up : lw.sh_up;
        const Wt& dn = is_dense(l) ? lw.down : lw.sh_down;
        const int width = is_dense(l) ? DFF : FF;
        if (can_q32(up)) {
            m5n_read_quant(R, fp(lw.fr), fp(lw.ffn_norm), eps, nullptr, act.q, act.s, T, st);
            gemm(up, nullptr, hg, T, st, nullptr, true);
        } else {
            m5n_read(R, fp(lw.fr), fp(lw.ffn_norm), eps, xf, T, st);
            gemm(up, xf, hg, T, st);
        }
        if (can_q32(dn)) {
            m5n_relu2_quant(hg, act.q, act.s, (size_t)T * width, clamp, st);
            gemm(dn, nullptr, ys, T, st, nullptr, true);
        } else {
            m5n_relu2(hg, hg, (size_t)T * width, clamp, st);
            gemm(dn, hg, ys, T, st);
        }
        op_edit(ys, D, lw.ffn_edit, T, D, st);
    }

    // one lot k of nl resident lots of a long step (T > MOE_T); lot 0 also plans the lots, quantizes zl into xq and
    // initializes yg
    void moe_lot(int l, int T, cudaStream_t st, int k, int nl) {
        const int LA = (int)am();
        if (!k)
            m5n_lot_plan(ids, rslot, T, LA, nl, lcnt, lgb, lng, lgs, loff, lrn, ppos, rows, st);
        moe_pass(l, T, st, zl, nullptr, wts, nullptr, nullptr, 0, LA,
                 { lng + k, lgs + (size_t)k * NE, loff + (size_t)k * (NE + 1), rows + (size_t)k * LA, lrn, k * LA }, !k, xq);
        m5n_lot_gather(yd, ppos, wts, yg, T, k * LA, LA, lrn, !k, st);
    }

    // the routed experts on the GPU into yg: the resident ones, or (slab) a stream batch's nb, in slab's slots by smap, of
    // nr rows (adding to yg); a step longer than MOE_T in passes of MOE_T tokens, each with a plan of its own (a stream
    // batch in one pass when its rows fit a pass's). xp: a batch's plan from the CPU (xpd's layout; nr rows, adding to nu
    // tokens; xq quantized first if xq0) in place of the plan of every assignment, its sum, and that added to yg
    void moe(int l, int T, cudaStream_t st, const uint8_t* slab = nullptr, int nb = 0, int nr = 0, const int* smap = nullptr,
             const int* xp = nullptr, int nu = 0, bool xq0 = false) {
        if (xp) {
            moe_pass(l, T, st, zl, nullptr, wts, nullptr, slab, nb, nr, { xp, xp + 1, xp + 1 + nb, xp + 2 + 2 * nb }, xq0, xq);
            const int* tok = xp + 2 + 2 * nb + nr;
            if (nu)
                m5n_moe_scatter(yd, tok, tok + nu, tok + 2 * nu + 1, wts, yg, nu, st);
            return;
        }
        if (!slab && T > MOE_T) {   // the resident experts of a long step: in lots of experts, each read once
            const int LA = (int)am(), nl = (T * TOPK + LA - 1) / LA;
            for (int k = 0; k < nl; k++)
                moe_lot(l, T, st, k, nl);
            return;
        }
        float* out = slab ? xyg : yg;
        const Plan pl{ ng, gslot, goff, rows };
        if (T <= MOE_T || (slab && nr <= (int)am())) {   // a stream batch whose rows fit: one pass over the step
            if (slab)
                m5n_moe_plan(ids, smap, T, ng, gslot, goff, rows, ppos, xnmiss, st);
            moe_pass(l, T, st, zl, slab ? ppos : pos, wts, out, slab, nb, slab ? nr : T * TOPK, pl);
        } else
            for (int t0 = 0; t0 < T; t0 += MOE_T) {
                const int n = std::min(MOE_T, T - t0);
                const size_t a = (size_t)t0 * TOPK;
                m5n_moe_plan(ids + a, smap, n, ng, gslot, goff, rows, ppos, xnmiss, st);
                moe_pass(l, n, st, zl + (size_t)t0 * DL, ppos, wts + a, out + (size_t)t0 * DL, slab, nb, std::min(nr, n * TOPK), pl);
            }
        if (slab)
            op_add(yg, xyg, (size_t)T * DL, st);
    }

    // a pass's plan (device): its groups (ng, gslot, off) and their rows; rn: the rows past r0 (0 .. A; null: A)
    struct Plan {
        const int *ng, *gslot, *off, *rows;
        const int* rn = nullptr;
        int r0 = 0;
    };

    // one pass of moe(): T tokens' rows zr (quantized into za first if quant), plan p's groups and pos, A rows at most,
    // into out (ps null: the caller adds the rows)
    void moe_pass(int l, int T, cudaStream_t st, const float* zr, const int* ps, const float* ws, float* out, const uint8_t* slab, int nb,
                  int A, const Plan& p, bool quant = true, const CuAct& za = CuAct{}) {
        const int *png = p.ng, *pgs = p.gslot, *poff = p.off, *prow = p.rows;
        const CuAct& zq = za.q ? za : act;
        const XCache::Layer& xl = xc->L[l];
        const int gmax = slab ? nb : std::min({ A, (int)xl.ex.size(), NE });
        const uint8_t* wu = slab ? slab : xl.slab;
        const size_t sb = slab ? xr_bytes : xl.bytes;   // a slot's bytes
        const uint8_t* wd = wu + FF * xl.ldg;
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        if (quant)
            cu_quant(xl.tg, zr, T, DL, zq, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, DL, png, poff, gmax, tiles);
            cu_mma_grouped(xl.tg, wu, xl.ldg, sb, tiles, pgs, poff, prow, gmax, A, zq, gu, FF, DL);
        } else {
            cu_gemv_grouped(xl.tg, wu, xl.ldg, sb, png, pgs, poff, prow, gmax, zq, gu, FF, DL);
        }
        if (!is_fl(xl.td) && cu_act(xl.td) == (32 << 8) && !(mma && cu_fp4(xl.td, FF))) {
            m5n_relu2_quant(gu, act.q, act.s, (size_t)A * FF, clamp, st, p.rn, p.r0, FF);
        } else {
            m5n_relu2(gu, gu, (size_t)A * FF, clamp, st);
            cu_quant(xl.td, gu, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
        }
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, png, poff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, wd, xl.ldd, sb, tiles, pgs, poff, nullptr, gmax, A, act, yd, DL, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, sb, png, pgs, poff, nullptr, gmax, act, yd, DL, FF);
        if (ps)
            m5n_moe_gather(yd, ps, ws, out, T, st);
    }

    // the FFN's write: a dense block's output, or the MoE's (the routed latent, resident and CPU, normed and projected up,
    // plus the shared expert)
    void combine(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        if (is_dense(l)) {
            m5n_write(R, ys, nullptr, fp(lw.fw), fp(lw.fk), T, st);
        } else if (is_moe(l)) {
            if (can_q32(lw.lup)) {
                m5n_latent_norm_quant(!xc->L[l].ex.empty() ? yg : nullptr, hyr, nmiss, fp(lw.lnorm), eps, act.q, act.s, T, st);
                gemm(lw.lup, nullptr, yl, T, st, nullptr, true);
            } else {
                m5n_latent_norm(!xc->L[l].ex.empty() ? yg : nullptr, hyr, nmiss, fp(lw.lnorm), eps, rn, T, st);
                gemm(lw.lup, rn, yl, T, st);
            }
            op_edit(yl, D, lw.ffn_edit, T, D, st);
            m5n_write(R, yl, ys, fp(lw.fw), fp(lw.fk), T, st);
        }
        // FB_M5N_DUMP=<prefix> (with --graphs 0): the residual after block l of this stage's n-th step into <prefix>.<n>.<l>.f32
        static const char* dump = getenv("FB_M5N_DUMP");
        static int nstep[NL] = {};
        if (dump && T > graph_max) {
            vector<float> h((size_t)T * DR);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), R, h.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = fopen((string(dump) + "." + to_string(nstep[l]++) + "." + to_string(l) + ".f32").c_str(), "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
    }

    void head(int nlog, cudaStream_t st) {
        op_gather_rows(R, DR, nlog, Rg, md, st);
        if (can_q32(out)) {
            m5n_read_quant(Rg, fp(out_read), fp(out_norm), eps, nullptr, act.q, act.s, nlog, st);
            gemm(out, nullptr, logits, nlog, st, nullptr, true);
        } else {
            m5n_read(Rg, fp(out_read), fp(out_norm), eps, xh, nlog, st);
            gemm(out, xh, logits, nlog, st);
        }
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
    }

    // ---- the MTP layer (last stage): the step's mtp_rows rows (mm: their slots and positions, mrow: their rows of R, me: the
    // embeddings of the tokens after them) through its input projection into its KV cache; then the block and the lm head's
    // argmax on the mtp_drafts draft rows (mm->lrow, at mq's positions). With the chain (mtp_levels) each further level runs
    // the block on the previous one's normed output and its drafts' embeddings, one position on (mq + level), into dids +
    // level * LMAX (the draft head's probability in dprob)
    void mtp_layer(cudaStream_t st) {
        const int T = mtp_rows, nf = mtp_drafts, nl = mtp_levels;
        m5n_read_rows(R, mrow, fp(out_read), fp(out_norm), eps, y, T, st);   // the target's hidden: the head's read of the row
        mtp_input(me, y, mx, T, mm, st);
        if (!nf)
            return;   // a prompt-only step just fills the MTP cache

        op_gather_rows(mx, D, nf, mh, mm, st);
        mtp_block(mh, nf, mq, dids, nullptr, st);
        for (int lv = 1; lv < nl; lv++) {
            m5n_embed_q8(embq, dids + (lv - 1) * LMAX, nf, me, st);
            mtp_input(me, mo, mh, nf, mq + lv, st);
            mtp_block(mh, nf, mq + lv, dids + lv * LMAX, dprob + lv * LMAX, st);
        }
    }

    // the block's input of T rows, xo = W_eh [RMSNorm(e; enorm) | RMSNorm(h; hnorm)] (embedding first), and its attention's
    // K, V and index keys at m's positions
    void mtp_input(const float* e, const float* h, float* xo, int T, const Meta* m, cudaStream_t st) {
        const Layer& lw = mtp.b;
        op_rms(e, D, hg, 2 * D, fp(mtp.enorm), 1, T, D, eps, st);
        op_rms(h, D, hg + D, 2 * D, fp(mtp.hnorm), 1, T, D, eps, st);
        gemm(mtp.eh, hg, xo, T, st);
        op_rms(xo, D, x, D, fp(lw.attn_norm), 1, T, D, eps, st);
        const Wt* kw[3] = { &lw.k, &lw.v, &lw.ik };
        float* ky[3] = { kk, vv, ikb };
        gemm_multi(kw, ky, 3, x, T, st);
        m5n_layernorm(ikb, fp(lw.ikn_w), fp(lw.ikn_b), ikb, T, ID, leps, st);
        m5n_kv_put(kk, vv, ikb, Km, kvt, T, m, st);
    }

    // the block over nf rows of input xi at m's positions (their K and V in the cache): attention as attention()'s, the latent
    // MoE of the shortcut RMSNorm(xi; short) with every expert resident (slot e: expert e) and the shared expert of
    // RMSNorm(xi + a; ffn), the output RMSNorm(xi + a + moe; norm) into mo, the lm head's argmax into did (its probability
    // into prob, if given)
    void mtp_block(const float* xi, int nf, const Meta* m, int* did, float* prob, cudaStream_t st) {
        const Layer& lw = mtp.b;
        op_rms(xi, D, x, D, fp(lw.attn_norm), 1, nf, D, eps, st);
        gemm(lw.q, x, q, nf, st);
        if (can_q32(lw.iq)) {
            m5n_layernorm_quant(x, fp(lw.iqn_w), fp(lw.iqn_b), act.q, act.s, nf, D, leps, st);
            gemm(lw.iq, nullptr, iq, nf, st, nullptr, true);
        } else {
            m5n_layernorm(x, fp(lw.iqn_w), fp(lw.iqn_b), xn, nf, D, leps, st);
            gemm(lw.iq, xn, iq, nf, st);
        }
        op_gemvf(lw.iw, 0, x, iwt, nf, IH, D, st, 1024);
        for (int t0 = 0; t0 < nf; t0 += QC) {
            const int nq = std::min(QC, nf - t0);
            m5n_idx_score(iq, iwt, Km, kvt, isc, CTX, t0, nq, m, st);
            m5n_idx_top(isc, CTX, sel, t0, nq, m, st);
        }
        m5n_attn(q, Km, sel, kvt, o, part, nf, m, st);
        gemm(lw.wo, o, y, nf, st);
        op_add(y, xi, (size_t)nf * D, st);   // the residual after the attention
        op_rms(y, D, xf, D, fp(lw.ffn_norm), 1, nf, D, eps, st);
        op_rms(xi, D, xs, D, fp(lw.short_norm), 1, nf, D, eps, st);

        gemm(lw.router, xs, lg, nf, st);
        m5n_route(lg, fp(lw.bias), rscale, nf, ids, wts, dslot_all, ng, gslot, goff, rows, pos, nmiss, st);
        gemm(lw.ldown, xs, zl, nf, st);
        const int A = nf * TOPK, gmax = std::min(A, NE);
        const Wt &eu = mtp.up, &ed = mtp.down;
        cu_quant(eu.type, zl, nf, DL, act);
        cu_gemv_grouped(eu.type, eu.p, eu.ld, eu.ld * FF, ng, gslot, goff, rows, gmax, act, gu, FF, DL);
        if (can_q32(ed)) {
            m5n_relu2_quant(gu, act.q, act.s, (size_t)A * FF, clamp, st);
        } else {
            m5n_relu2(gu, gu, (size_t)A * FF, clamp, st);
            cu_quant(ed.type, gu, A, FF, act);
        }
        cu_gemv_grouped(ed.type, ed.p, ed.ld, ed.ld * DL, ng, gslot, goff, nullptr, gmax, act, yd, DL, FF);
        m5n_moe_gather(yd, pos, wts, yg, nf, st);
        if (can_q32(lw.lup)) {
            m5n_latent_norm_quant(yg, nullptr, nmiss, fp(lw.lnorm), eps, act.q, act.s, nf, st);
            gemm(lw.lup, nullptr, yl, nf, st, nullptr, true);
        } else {
            m5n_latent_norm(yg, nullptr, nmiss, fp(lw.lnorm), eps, rn, nf, st);
            gemm(lw.lup, rn, yl, nf, st);
        }
        gemm(lw.sh_up, xf, hg, nf, st);
        if (can_q32(lw.sh_down)) {
            m5n_relu2_quant(hg, act.q, act.s, (size_t)nf * FF, clamp, st);
            gemm(lw.sh_down, nullptr, ys, nf, st, nullptr, true);
        } else {
            m5n_relu2(hg, hg, (size_t)nf * FF, clamp, st);
            gemm(lw.sh_down, hg, ys, nf, st);
        }
        op_add(yl, ys, (size_t)nf * D, st);
        op_add(yl, y, (size_t)nf * D, st);
        op_rms(yl, D, mo, D, fp(mtp.norm), 1, nf, D, eps, st);
        gemm(out, mo, logits, nf, st);
        op_argmax_rows(logits, nf, NV, nullptr, did, st, prob, amx);
    }

    // the MTP pass's rows (a CPU job after sampling): every row of the step whose next token is known now (a rejected
    // draft's row is not), with that token's embedding; a draft row at the last of each sampled segment, at its position p;
    // with the chain (when some sampled segment may verify it) level lv at p + lv where the sequence's pages and the context
    // reach it, else at position 0 of the trash page (its draft unused)
    void mtp_meta(vector<Seg>& sg) {
        const Tensor& te = tc.model.get("token_embd.weight");
        Meta& Mm = *hmm;
        meta_init(Mm);
        mtp_levels = std::any_of(sg.begin(), sg.end(), [](const Seg& g) { return g.sample && g.chain_ok; }) ? depth : 1;
        for (int lv = 0; lv < mtp_levels; lv++)
            meta_init(hmq[lv]);
        int n = 0, nf = 0, r = 0, i = 0;   // rows, draft rows, the segment's first row of the step, the segment
        auto row = [&](const Seg& g, int k, int next) {
            hmrow[n] = r + k;
            Mm.pos[n] = g.p0 + k;
            Mm.slot[n] = g.sq->slot;
            Mm.tseg[n] = i;
            deq(te.type, te.row(next), D, hme + (size_t)n * D);
            n++;
        };

        for (Seg& g : sg) {
            const int len = (int)g.tok.size();
            Mm.s0[i] = n;
            Mm.sslot[i] = g.sq->slot;
            Mm.poff[i] = Mm.npages;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), Mm.page + Mm.npages);
            Mm.npages += (int)g.sq->pages.size();
            if (g.draft >= 0) {
                for (int k = 0; k < g.acc; k++)
                    row(g, k, g.outs[k]);
            } else {
                for (int k = 0; k < len; k++) {
                    const int next = k + 1 < len ? g.tok[k + 1] : g.sample ? g.out : g.follow;
                    if (next >= 0)
                        row(g, k, next);
                }
            }

            if (g.sample) {
                const int p = Mm.pos[n - 1], room = (int)g.sq->pages.size() * KP;
                g.mchain = 0;
                for (int lv = 0; lv < mtp_levels; lv++) {
                    Meta& C = hmq[lv];
                    const bool ok = !lv || (g.chain_ok && p + lv < room && p + lv < CTX && g.mchain == lv - 1);
                    g.mchain += lv && ok;
                    C.pos[nf] = ok ? p + lv : 0;
                    C.slot[nf] = C.sslot[nf] = g.sq->slot;
                    C.tseg[nf] = C.s0[nf] = C.lrow[nf] = nf;
                    C.sn[nf] = 1;
                    C.poff[nf] = C.npages;
                    if (ok) {
                        std::copy(g.sq->pages.begin(), g.sq->pages.end(), C.page + C.npages);
                        C.npages += (int)g.sq->pages.size();
                    } else {
                        C.page[C.npages++] = trash;
                    }
                }

                g.mfull = nf;
                Mm.lrow[nf++] = n - 1;
            }

            Mm.sn[i] = n - Mm.s0[i];
            r += len;
            i++;
        }

        Mm.T = n;
        Mm.nlog = nf;
        Mm.nseg = i;
        Mm.n2 = Mm.nc = 0;
        for (int lv = 0; lv < mtp_levels; lv++) {
            Meta& C = hmq[lv];
            C.T = C.nlog = C.nseg = nf;
            C.n2 = C.nc = 0;
        }

        mtp_rows = n;
        mtp_drafts = nf;
    }

    // n rows of the residual r as the head's read has them before its norm, sum_s sigmoid(r_s) S_s, into x: Residual view's
    // rows (the dense models': their last layer's before the norm)
    void mix(const float* r, float* x, int n) const {
        for (int t = 0; t < n; t++)
            for (int i = 0; i < D; i++) {
                const float* s = r + (size_t)t * DR + i;
                x[(size_t)t * D + i] = mixc[0] * s[0] + mixc[1] * s[D] + mixc[2] * s[2 * D];
            }
    }

    // as qfn::Model::sample_cand
    int sample_cand(int r, const Sampling& sp, std::mt19937& rng) {
        const int n = hccnt[r];
        if (n < 1 || n > CCAP) {
            thread_local vector<float> row(NV);
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(row.data(), logits + (size_t)r * NV, (size_t)NV * 4, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(d0));
            return sample(row.data(), sp, rng);
        }

        const float* v = hcval + (size_t)r * CCAP;
        const int* t = hcidx + (size_t)r * CCAP;
        thread_local vector<int> o;
        o.resize(n);
        for (int i = 0; i < n; i++)
            o[i] = i;
        int k = sp.temp <= 0 ? 1 : std::min(sp.top_k, n);
        std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && t[a] < t[b]); });
        if (sp.temp <= 0)
            return t[o[0]];

        vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += p[i] = std::exp((v[o[i]] - v[o[0]]) / sp.temp);
        while (k > 1 && p[k - 1] < sp.min_p)
            sum -= p[--k];
        double acc = 0;
        int m = 0;
        while (m < k) {
            acc += p[m++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(p.begin(), p.begin() + m);
        return t[o[dist(rng)]];
    }

    // as qfn::Model::sample, over this vocabulary; without top-k only the logits above min-p's floor (less a margin, the cut
    // below stays exact) are sorted, not the 262144 (its default: 30 ms a token)
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k <= 256) {
            k = g_glue.topk(lo, NV, k, idx.data());
        } else {
            const float floor = sp.min_p > 0 ? g_glue.max(lo, NV) + sp.temp * logf(sp.min_p) - 0.01f : -INFINITY;
            const int c = g_glue.above(lo, NV, floor, idx.data(), NV);
            k = std::min(k, c);
            if (k == c)
                std::sort(idx.begin(), idx.begin() + c, better);
            else
                std::partial_sort(idx.begin(), idx.begin() + k, idx.begin() + c, better);
        }

        vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += p[i] = std::exp((lo[idx[i]] - lo[idx[0]]) / sp.temp);
        while (k > 1 && p[k - 1] < sp.min_p)
            sum -= p[--k];
        double acc = 0;
        int n = 0;
        while (n < k) {
            acc += p[n++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(p.begin(), p.begin() + n);
        return idx[dist(rng)];
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hR (every stream)
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            float* r = hR + (size_t)i * DR;
            if (img[i])
                memcpy(r, img[i], D * 4);
            else
                deq(t.type, t.row(tok[i]), D, r);
            for (int c = 1; c < NR; c++)
                memcpy(r + c * D, r, D * 4);
        }
    }

    // the CPU experts, as glm::Model's, in the latent: rows of DL in and out, FF hidden
    using Scratch = qfn::Model::Scratch;

    struct Moe {
        vector<vector<pair<int, float>>> rows;
        uint32_t mcnt[NE] = {};
        bool streamed[NE] = {};
        vector<int> used, u0, ord;
        vector<uint8_t*> qxe, qh;
        vector<float*> h, out;
        Scratch buf;
        int C = 1;
        int at_g = 0, at_d = 0;
        size_t lda_g = 0, lda_d = 0;
        bool preq_h = false;
        vector<fio::BlobLru::Blob> w;
        vector<vector<int>> reads;   // per CPU domain: the experts its DRAM cache misses
        vector<vector<int>> hits;    // and those it holds
        vector<Job*> after;          // a missed expert's up rows, released by its read
        std::once_flag once;
        vector<Job*> down;
        atomic<int> columns[RC]{};
    };

    const uint8_t* bundle(Moe& mo, int l, int ui) {
        if (xc->full)
            return xc->preloaded(l, mo.used[ui]);
        return mo.w[ui]->data();
    }

    // the prefill stream's experts of a block, ascending (the files' order), and their rows
    struct Stream {
        vector<int> e, n;
    };

    // block l's routing of T tokens (from the GPU): the misses' rows by expert; with xr, the misses of at least xr_rows
    // rows go to the stream instead of the CPU; inputs: populate rows and quantize inputs now, else deferred to routing_inputs
    void routing(Moe& mo, int l, int T, int workers, bool tail, int xr_rows = 0, Stream* xr = nullptr, bool inputs = true) {
        const int* rid = hids + l * a2();
        const int* rpos = hpos + l * a2();
        const float* rwts = hwts + l * a2();
        int hit = 0;
        uint32_t hist[NE] = {};   // (one atomic add an expert, not one a routing)
        for (int i = 0; i < T * TOPK; i++) {
            const int e = rid[i];
            hist[e]++;
            if (rpos[i] < 0)
                mo.mcnt[e]++;
            else
                hit++;
        }
        for (int e = 0; e < NE; e++)
            if (hist[e])
                xc->cnt[l * NE + e].fetch_add(hist[e], std::memory_order_relaxed);

        xc->n_hit += hit;
        xc->n_all += T * TOPK;
        xc->recent(l, rid, T * TOPK, T);
        if (xr)
            for (int e = 0; e < NE; e++)
                if (mo.mcnt[e] && (int)mo.mcnt[e] >= xr_rows) {
                    xr->e.push_back(e);
                    xr->n.push_back((int)mo.mcnt[e]);
                    mo.streamed[e] = true;
                }

        if (tail || inputs) {
            mo.rows.resize(NE);
            for (int e = 0; e < NE; e++)
                if (mo.mcnt[e] && !mo.streamed[e])
                    mo.rows[e].reserve(mo.mcnt[e]);
            for (int i = 0; i < T * TOPK; i++) {
                const int e = rid[i];
                if (rpos[i] < 0 && !mo.streamed[e])
                    mo.rows[e].push_back({ i / TOPK, rwts[i] });
            }
            if (tail) {
                if (xc->skip_tail(mo.rows, rid, rpos, rwts, T, TOPK))
                    memset(hyr, 0, (size_t)T * DL * 4);
                for (int e = 0; e < NE; e++)
                    mo.mcnt[e] = (uint32_t)mo.rows[e].size();
            }
        }

        const int nd = (int)xc->dram.size();
        for (int d = 0; d < nd; d++) {
            mo.u0.push_back((int)mo.used.size());
            for (int i = d; i < NE; i += nd)
                if (mo.mcnt[i] && !mo.streamed[i])
                    mo.used.push_back(i);
        }

        mo.u0.push_back((int)mo.used.size());
        if (xr && !xr->e.empty() && mo.used.empty())   // every miss streamed: the combine still reads the CPU's sum
            memset(hyr, 0, (size_t)T * DL * 4);
        for (int d = 0; d < nd; d++)
            std::stable_sort(mo.used.begin() + mo.u0[d], mo.used.begin() + mo.u0[d + 1],
                             [&](int a, int b) { return mo.mcnt[a] > mo.mcnt[b]; });
        const int n = (int)mo.used.size();
        for (int k = 0; k < n; k++)
            mo.ord.push_back(k);
        std::sort(mo.ord.begin(), mo.ord.end(), [&](int i, int j) { return mo.used[i] < mo.used[j]; });

        // few misses: each expert's rows in chunks over the workers, up to 12 (whole panels of 64 columns each); a
        // decoding step's in the fewest rounds of the largest chunk (an item's own cost about a quarter panel), the
        // fewest chunks of those
        mo.C = std::clamp(workers / std::max(n, 1), 1, DL / 64);
        float best = 1e30f;
        for (int c = 1; T <= HOST_T && c <= DL / 64; c++) {
            const float x = (float)((n * c + workers - 1) / workers) * ((DL / 64 + c - 1) / c + 0.25f);
            if (x < best)
                best = x, mo.C = c;
        }
        if (inputs)
            routing_inputs(mo, l, T);
    }

    // the CPU experts' inputs of a routing: deferred rows fill (when count deferred it), active tokens' latent quantized once
    void routing_inputs(Moe& mo, int l, int T) {
        const int n = (int)mo.used.size();
        if (mo.rows.empty() && n) {
            const int* rid = hids + l * a2();
            const int* rpos = hpos + l * a2();
            const float* rwts = hwts + l * a2();
            mo.rows.resize(NE);
            for (int e : mo.used)
                mo.rows[e].reserve(mo.mcnt[e]);
            for (int i = 0; i < T * TOPK; i++) {
                const int e = rid[i];
                if (rpos[i] < 0 && !mo.streamed[e])
                    mo.rows[e].push_back({ i / TOPK, rwts[i] });
            }
        }
        const auto& xl = xc->L[l];
        mo.at_g = cpug::act_type(xl.tg, DL);
        mo.at_d = cpug::act_type(xl.td, FF);
        mo.lda_g = cpug::row_bytes(mo.at_g, DL);
        mo.lda_d = cpug::row_bytes(mo.at_d, FF);
        mo.preq_h = (64 % fb::kTypes[mo.at_d].block == 0) || mo.C == 1;

        mo.qxe.resize(n);
        mo.qh.resize(n);
        mo.h.resize(n);
        mo.out.resize(n);
        mo.w.resize(n);
        size_t Rn = 0, Rn_copy = 0;
        for (int e : mo.used) {
            const size_t m = mo.rows[e].size();
            Rn += m;
            if (m > 1)
                Rn_copy += m;
        }
        if (!Rn)
            return;

        // each active token's latent input quantized once, not per expert and per chunk
        thread_local vector<int> tmap, atok;
        if ((int)tmap.size() < T)
            tmap.resize(T);
        std::fill(tmap.begin(), tmap.begin() + T, -1);
        atok.clear();
        atok.reserve(std::min<size_t>(T, Rn));
        for (int e : mo.used)
            for (const auto& r : mo.rows[e])
                if (tmap[r.first] < 0) {
                    tmap[r.first] = (int)atok.size();
                    atok.push_back(r.first);
                }

        auto fl = [](size_t bytes) -> size_t { return ((bytes + 63) / 64) * 16; };
        const size_t n_out = fl(Rn * DL * 4);
        const size_t n_h = mo.preq_h ? 0 : fl(Rn * FF * 4);
        const size_t n_qtok = fl(atok.size() * mo.lda_g + 64);
        const size_t n_qxe = Rn_copy ? fl(Rn_copy * mo.lda_g + 64) : 0;
        const size_t n_qh = mo.preq_h ? fl(Rn * mo.lda_d + 64) : 0;
        float* f = mo.buf.get(n_out + n_h + n_qtok + n_qxe + n_qh);
        float* p_out = f;
        f += n_out;
        float* p_h = mo.preq_h ? nullptr : f;
        f += n_h;
        uint8_t* qtok = (uint8_t*)f;
        f += n_qtok;
        uint8_t* p_qxe = (uint8_t*)f;
        f += n_qxe;
        uint8_t* p_qh = (uint8_t*)f;

        for (size_t i = 0; i < atok.size(); i++)
            qfn::quant_act(mo.at_g, hxf + (size_t)atok[i] * DL, qtok + i * mo.lda_g, DL);

        for (int ui = 0; ui < n; ui++) {
            const auto& r = mo.rows[mo.used[ui]];
            const size_t m = r.size();
            mo.out[ui] = p_out;
            p_out += m * DL;
            if (mo.preq_h) {
                mo.qh[ui] = p_qh;
                p_qh += m * mo.lda_d;
            } else {
                mo.h[ui] = p_h;
                p_h += m * FF;
            }
            if (m == 1) {
                mo.qxe[ui] = qtok + (size_t)tmap[r[0].first] * mo.lda_g;
            } else {
                mo.qxe[ui] = p_qxe;
                for (size_t i = 0; i < m; i++)
                    memcpy(p_qxe + i * mo.lda_g, qtok + (size_t)tmap[r[i].first] * mo.lda_g, mo.lda_g);
                p_qxe += m * mo.lda_g;
            }
        }
    }

    // the first column of chunk k of C over w columns (whole panels of 64), and the chunk of column x
    static int span(int w, int C, int k) { return (int)((int64_t)(w / 64) * k / C) * 64; }
    static int chunk_of(int w, int C, int x) {
        int k = 0;
        while (k + 1 < C && span(w, C, k + 1) <= x)
            k++;
        return k;
    }

    void expert_gu(int l, Moe& mo, int item) {   // the up rows, relu2 (no gate), and L1-hot hidden quantization
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        thread_local vector<float> up;
        const size_t need = (size_t)M * n;
        if (up.size() < need)
            up.resize(need);
        cpug::run(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.qxe[ui], mo.lda_g, M, DL, up.data(), n);
        const size_t qoff = mo.preq_h ? cpug::row_bytes(mo.at_d, r0) : 0;
        for (int i = 0; i < M; i++) {
            float* ur = up.data() + (size_t)i * n;
            float* hd = mo.preq_h ? ur : mo.h[ui] + (size_t)i * FF + r0;
            for (int k = 0; k < n; k++) {
                const float v = ur[k];
                if (!(v > 0.f)) {
                    hd[k] = 0.f;
                } else {
                    const float c = clamp * std::tanh(v / clamp);
                    hd[k] = c * c;
                }
            }
            if (mo.preq_h)
                qfn::quant_act(mo.at_d, ur, mo.qh[ui] + (size_t)i * mo.lda_d + qoff, n);
        }
    }

    void expert_down(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(DL, mo.C, item % mo.C), n = span(DL, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        if (mo.preq_h) {
            cpug::run(xl.td, b + FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.qh[ui], mo.lda_d, M, FF, mo.out[ui] + r0, n, (size_t)DL * 4);
        } else {
            thread_local vector<uint8_t> scratch;
            const size_t lda = cpug::quantize(xl.td, mo.h[ui], M, FF, scratch, qfn::quant_act);
            cpug::run(xl.td, b + FF * xl.ldg + r0 * xl.ldd, xl.ldd, scratch.data(), lda, M, FF, mo.out[ui] + r0, n, (size_t)DL * 4);
        }
    }

    void reduce(Moe& mo, int T, int item) {
        const int c0 = item * (DL / RC), n = DL / RC;
        auto row = [&](int t) { return hyr + (size_t)t * DL + c0; };
        for (int t = 0; t < T; t++)
            memset(row(t), 0, n * 4);
        for (int k : mo.ord) {
            auto& r = mo.rows[mo.used[k]];
            for (size_t i = 0; i < r.size(); i++)
                g_glue.axpy(row(r[i].first), mo.out[k] + i * DL + c0, r[i].second, n);
        }
    }

    void reduce_ready(Moe& mo, int T, int item) {
        const int c0 = span(DL, mo.C, item % mo.C), c1 = span(DL, mo.C, item % mo.C + 1);
        for (int c = c0 / (DL / RC); c <= (c1 - 1) / (DL / RC); c++)
            if (mo.columns[c].fetch_sub(1) == 1)
                reduce(mo, T, c);
    }

    // ---- snapshots (rt/kvstore.h), in block order so they restore under any split: a slot's GDP states and conv tails
    // (its current buffer); a page's rows of each attention block, whole, then the MTP layer's

    template <class Stages> static size_t snap_state(Stages& st0, int slot, int sbuf, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t sb = st0[0]->sbytes(), lS = GS * sb, lC = (size_t)3 * GC * 4;
        const size_t oC = NGDP * lS;
        for (auto* m : st0) {
            if (!ps)
                continue;
            const int dev = m->g->device, k0 = gdp_before(m->l0);
            const size_t b = sbuf_first(slot, m->n2, m->nc(), m->nbuf) + sbuf % sbuf_count(slot, m->n2, m->nc(), m->nbuf);
            if (m->sS) {
                ps->push_back({ dev, (uint8_t*)m->S + b * m->sS * sb, m->sS * sb, h + k0 * lS });
                ps->push_back({ dev, (uint8_t*)(m->ctail + b * m->sC), m->sC * 4, h + oC + k0 * lC });
            }
        }

        return oC + NGDP * lC;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t n = M5N_PAGE * kv_bytes(st0[0]->kvt);
        const bool mtp = st0.back()->has_mtp;   // the MTP layer's rows after the attention blocks'
        for (auto* m : st0)
            if (ps) {
                for (int i = 0; i < m->natt(); i++)
                    ps->push_back({ m->g->device, (uint8_t*)m->kvp + ((size_t)i * m->npage + page) * n, n,
                                    h + (attn_before(m->l0) + i) * n });
                if (m->has_mtp)
                    ps->push_back({ m->g->device, (uint8_t*)m->Km + (size_t)page * n, n, h + NATT * n });
            }
        return (NATT + mtp) * n;
    }
};

// one wave: the stages in block order
struct Pipe {
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;

    Model& at(int l) {
        for (Model* m : stages)
            if (l < m->l1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    // per-step state for opportunistic multi-layer NVMe prefetch into XCache::pre (class-2 IO, 0 writes to BlobLru)
    struct PreRun {
        atomic<int> cur_layer{ -1 };   // latest MoE layer started (never start new prefetch <= cur_layer)
        atomic<bool> owned{ false };   // true when this step acquired xc->pre_active
        atomic<bool> stop{ false };    // set once last_moe starts or no candidates remain
        int last_moe = -1;
        mutex mu;                      // guards cursor (next_l, next_i)
        int next_l = 0;
        size_t next_i = 0;
        vector<int> cands[NL];         // per MoE layer: non-GPU, non-DRAM candidate experts sorted by drec desc
    };

    // the CPU experts of block l, as glm::Pipe::cpu_experts (their output rows in the latent)
    Job* cpu_experts(Step* s, Model* m, const shared_ptr<Model::Moe>& mo, int l, int T, Job* ready, function<void()> route,
                     const shared_ptr<PreRun>& pr = {}) {
        XCache* xc = m->xc;
        Job* sum = add_job(s, m->cpu, K_COMBINE, l);
        sum->prep = [mo](Job& j) {
            mo->w.clear();
            j.items = mo->used.empty() || mo->C > 1 ? 0 : Model::RC;
        };

        sum->cpu = [m, mo, T](Job&, int i) { m->reduce(*mo, T, i); };
        auto gate_up = [m, mo, l](int item) {   // chunk item % C of expert item / C (C 1: its down rows too)
            m->expert_gu(l, *mo, item);
            if (mo->C == 1) {
                m->expert_down(l, *mo, item);
                mo->w[item].reset();   // recycle uncached prompt blobs immediately back to the spare pool
            } else
                release(mo->down[item / mo->C]);
        };

        for (int d = 0; d < (int)xc->lane.size(); d++) {
            Job* gu = add_job(s, xc->lane[d], K_EXPERTS, l);
            gu->wait = 1;
            gu->deps.push_back(ready);
            gu->prep = [mo, d](Job& j) { j.items = (int)mo->hits[d].size() * mo->C; };
            gu->cpu = [mo, d, gate_up](Job&, int i) { gate_up(mo->hits[d][i / mo->C] * mo->C + i % mo->C); };
            edge(gu, sum);

            Job* rd = add_job(s, xc->io, K_LOAD, l);
            rd->prep = [=](Job& j) {
                std::call_once(mo->once, [&] {
                    route();
                    mo->reads.resize(xc->lane.size());
                    mo->hits.resize(xc->lane.size());
                    mo->after.resize(mo->used.size());
                    if (!mo->used.empty()) {
                        const uint64_t t = now_ns();
                        xc->n_miss += mo->used.size();
                        if (g_tel.xrow >= 0)
                            g_tel.emit({ t, t, s->id, (uint32_t)mo->used.size(), (uint16_t)g_tel.xrow, K_EXPERTS, (uint8_t)s->wave,
                                         (int16_t)l, 0 });
                    }

                    if (mo->C == 1 || mo->used.empty())
                        return;

                    mo->down.resize(mo->used.size());
                    for (int c = 0; c < Model::RC; c++) {
                        const int first = Model::chunk_of(DL, mo->C, c * (DL / Model::RC));
                        const int lastc = Model::chunk_of(DL, mo->C, (c + 1) * (DL / Model::RC) - 1);
                        mo->columns[c] = (int)mo->used.size() * (lastc - first + 1);
                    }

                    for (int dom = 0; dom < (int)xc->lane.size(); dom++) {
                        for (int ui = mo->u0[dom]; ui < mo->u0[dom + 1]; ui++) {
                            Job* down = mo->down[ui] = add_job(s, xc->lane[dom], K_EXPERTS, l);
                            down->items = down->wait = mo->C;
                            down->cpu = [=](Job&, int i) {
                                m->expert_down(l, *mo, ui * mo->C + i);
                                m->reduce_ready(*mo, T, i);
                            };

                            edge(down, sum);
                        }
                    }

                    s->left += (int)mo->down.size();
                });

                if (xc->full)
                    xc->full_hits += mo->u0[d + 1] - mo->u0[d];
                const bool use_pre = pr && pr->owned.load(std::memory_order_acquire);
                for (int ui = mo->u0[d]; ui < mo->u0[d + 1]; ui++) {
                    if (!xc->full) {
                        auto& cache = *xc->dram[d];
                        const uint64_t key = (uint64_t)l * NE + mo->used[ui];
                        if ((mo->w[ui] = cache.find(key))) {
                            cache.hits++;
                        } else if (!use_pre || !(mo->w[ui] = xc->pre.take(key))) {
                            Job* g = mo->after[ui] = add_job(s, xc->lane[d], K_EXPERTS, l);
                            g->items = mo->C;
                            g->wait = 1;
                            g->cpu = [mo, ui, gate_up](Job&, int i) { gate_up(ui * mo->C + i); };
                            edge(g, sum);
                            s->left++;
                            mo->reads[d].push_back(ui);
                            continue;
                        }
                    }

                    mo->hits[d].push_back(ui);
                }

                j.items = (int)mo->reads[d].size();
                release(gu);
            };

            // gate DRAM admission only on long prompt steps (>= 256 tokens) whose misses would churn hot decode experts
            rd->cpu = [xc, mo, l, d, prompt = s->prefill >= 256](Job&, int i) {
                const int ui = mo->reads[d][i];
                mo->w[ui] = xc->bundle(l, mo->used[ui], true, prompt);
                release(mo->after[ui]);
            };

            edge(ready, rd);
        }

        Job* done = add_job(s, m->cpu, K_COMBINE, l);
        done->prep = [mo](Job& j) {
            j.items = 0;
            mo->buf.release();
        };

        edge(sum, done);
        return sum;
    }

    // The prefill's stream (expert_policy hybrid) of block l: its experts XRB at a time through the XRH parts of the ring.
    // IO workers fill a part's pinned staging and its slot map once the part's previous upload is done: the DRAM cache's
    // bundles copied an item each, the rest read from the files straight into the staging by one item, all their reads in
    // flight at once. The h2d stream uploads them once the part's previous batch has run, the compute stream plans the
    // batch and runs it after the resident experts (xj) and the previous batch, adding to yg; the combine waits for the
    // last. With nl > 1 (long steps: lot 0 already ran ahead of xj), remaining resident lots 1 .. nl - 1 interleave one
    // per ring wave of H batches so later H2D uploads overlap resident compute instead of stalling behind the first H.
    // Called by count while it runs: count and xj have not completed, so edges from them hold
    void stream_experts(Step* s, Model* m, int l, int T, const shared_ptr<Model::Stream>& xr, Job* count, Job* xj, Job* cb, int nl = 0,
                        const shared_ptr<PreRun>& pr = {}) {
        static constexpr int H = Model::XRH, B = Model::XRB;
        XCache* xc = m->xc;
        const size_t before = s->jobs.size(), sb = Model::xr_bytes;
        const int n = (int)xr->e.size(), nbat = (n + B - 1) / B;

        // batches whose rows fit a pass get CPU-built plans (built in plan_j on a CPU worker in parallel with NVMe reads)
        auto xps = make_shared<vector<vector<int>>>(nbat);
        auto xpu = make_shared<vector<int>>(nbat, 0);
        vector<int> xpa(nbat, 0);
        auto ok = make_shared<vector<char>>(nbat, 0);
        int xfirst = nbat;
        bool any_cp = false;
        for (int b = 0; b < nbat; b++) {
            const int nb = std::min(B, n - b * B);
            int nr = 0;
            for (int i = 0; i < nb; i++)
                nr += xr->n[b * B + i];
            xpa[b] = nr;
            if (nr > 0 && nr <= (int)Model::am()) {
                (*ok)[b] = 1;
                if (!any_cp)
                    xfirst = b;
                any_cp = true;
            }
        }

        Job* plan_j = nullptr;
        if (any_cp) {
            plan_j = add_job(s, m->cpu, K_ROUTE, l);
            plan_j->urgent = true;
            plan_j->cpu = [m, l, T, xr, xps, xpu, ok, n, nbat, xpa](Job&, int) {
                const int* rid = m->hids + (size_t)l * m->a2();
                const int na = T * TOPK;
                vector<int> bat(NE, -1), base(n, 0);
                for (int k = 0; k < n; k++)
                    bat[xr->e[k]] = k;
                for (int b = 0; b < nbat; b++)
                    for (int i = 0, o = 0, nb = std::min(B, n - b * B); i < nb; i++) {
                        base[b * B + i] = o;
                        o += xr->n[b * B + i];
                    }
                struct Bp {
                    vector<int> rows, tok, start, ent;
                };
                vector<Bp> bp(nbat);
                for (int b = 0; b < nbat; b++)
                    if ((*ok)[b]) {
                        bp[b].rows.resize(xpa[b]);
                        bp[b].ent.reserve(2 * (size_t)xpa[b]);
                    }
                for (int i = 0; i < na; i++) {
                    const int k = bat[rid[i]];
                    if (k < 0 || !(*ok)[k / B])
                        continue;
                    Bp& q = bp[k / B];
                    const int p = base[k]++, t = i / TOPK;
                    q.rows[p] = t;
                    if (q.tok.empty() || q.tok.back() != t) {
                        q.tok.push_back(t);
                        q.start.push_back((int)q.ent.size() / 2);
                    }
                    q.ent.push_back(i);
                    q.ent.push_back(p);
                }
                for (int b = 0; b < nbat; b++) {
                    if (!(*ok)[b])
                        continue;
                    Bp& q = bp[b];
                    const int nb = std::min(B, n - b * B);
                    q.start.push_back((int)q.ent.size() / 2);
                    vector<int>& v = (*xps)[b];
                    v.reserve(2 + 2 * nb + q.rows.size() + q.tok.size() + q.start.size() + q.ent.size());
                    v.push_back(nb);
                    for (int j = 0; j < nb; j++)
                        v.push_back(j);
                    for (int j = 0, o = 0; j <= nb; j++) {
                        v.push_back(o);
                        if (j < nb)
                            o += xr->n[b * B + j];
                    }
                    v.insert(v.end(), q.rows.begin(), q.rows.end());
                    v.insert(v.end(), q.tok.begin(), q.tok.end());
                    v.insert(v.end(), q.start.begin(), q.start.end());
                    v.insert(v.end(), q.ent.begin(), q.ent.end());
                    (*xpu)[b] = (int)q.tok.size();
                }
            };
            edge(count, plan_j);
        }

        size_t dram_cap = 0;
        for (auto& c : xc->dram)
            dram_cap += c->cap;
        const bool do_pref = !xc->full && nbat > H && dram_cap >= (size_t)n * sb * 2;

        Job* prev = xj;
        int next_lot = 1;
        auto emit_lot = [&](int k) {
            Job* gl = add_job(s, m->g, K_EXPERTS, l, 0);
            gl->gpu = [m, l, T, k, nl](Job&, void* st) { m->moe_lot(l, T, (cudaStream_t)st, k, nl); };
            edge(prev, gl);
            prev = gl;
        };
        auto flush_lots = [&] {
            while (next_lot < nl)
                emit_lot(next_lot++);
        };
        Job *upp[H] = {}, *exq[H] = {};
        vector<Job*> rds(nbat, nullptr);
        for (int first = 0, b = 0; first < n; first += B, b++) {
            const int h = b % H, nb = std::min(B, n - first);
            const int nr = xpa[b];
            const bool cp = (*ok)[b] != 0;
            const int xa = xpa[b];
            int* xph = m->xph + h * Model::xpn();
            int* xpd = m->xpd + h * Model::xpn();
            uint8_t* hs = m->xrh + (size_t)h * B * sb;
            uint8_t* ds = m->xrd + (size_t)h * B * sb;
            int* hmap = m->xrmh + h * NE;
            int* dmap = m->xrmap + h * NE;
            struct Fill {
                vector<pair<int, fio::BlobLru::Blob>> hit;   // (slot, its DRAM copy)
                vector<int> miss;                            // slots read through the DRAM cache
                vector<fio::BlobLru::Blob> pre;              // pre-fetched DRAM blobs for batches past the initial ring fill
            };
            auto fills = make_shared<Fill>();
            Job* pref = nullptr;
            if (do_pref && b >= H) {
                // prefetch this batch's misses into the DRAM cache so rd only copies from DRAM into pinned staging
                pref = add_job(s, xc->io, K_LOAD, l);
                pref->urgent = true;
                pref->prep = [=](Job& j) {
                    fills->pre.resize(nb);
                    fills->miss.clear();
                    const bool use_pre = pr && pr->owned.load(std::memory_order_acquire);
                    for (int i = 0; i < nb; i++) {
                        const int e = xr->e[first + i];
                        const uint64_t key = (uint64_t)l * NE + e;
                        auto& cache = *xc->dram[xc->dom(e)];
                        if (auto w = cache.find(key)) {
                            cache.hits++;
                            fills->pre[i] = std::move(w);
                        } else if (use_pre && (w = xc->pre.take(key))) {
                            fills->pre[i] = std::move(w);
                        } else
                            fills->miss.push_back(i);
                    }
                    j.items = (int)fills->miss.size();
                };
                pref->cpu = [=](Job&, int k) {
                    const int i = fills->miss[k];
                    fills->pre[i] = xc->bundle(l, xr->e[first + i], true, true);
                };
                // bound pref lookahead to 2*H batches ahead so fills->pre never piles up hundreds of blobs on 8K steps
                edge(b < 2 * H ? count : rds[b - 2 * H], pref);
            }

            Job* rd = add_job(s, xc->io, K_LOAD, l);
            rds[b] = rd;
            rd->urgent = true;   // stream reads sit on the GPU's critical path ahead of CPU expert loads
            if (pref) {
                rd->prep = [=](Job& j) {
                    std::fill(hmap, hmap + NE, -1);
                    for (int i = 0; i < nb; i++)
                        hmap[xr->e[first + i]] = i;
                    j.items = nb;
                };
                rd->cpu = [=](Job&, int k) {
                    auto& w = fills->pre[k];
                    memcpy(hs + (size_t)k * sb, w->data(), xc->L[l].payload());
                    w.reset();
                };
                edge(pref, rd);
            } else {
                rd->prep = [=](Job& j) {
                    std::fill(hmap, hmap + NE, -1);
                    fills->hit.clear();
                    fills->miss.clear();
                    const bool use_pre = pr && pr->owned.load(std::memory_order_acquire);
                    for (int i = 0; i < nb; i++) {
                        const int e = xr->e[first + i];
                        hmap[e] = i;
                        if (xc->full) {
                            fills->hit.push_back({ i, nullptr });
                            continue;
                        }

                        const uint64_t key = (uint64_t)l * NE + e;
                        auto& cache = *xc->dram[xc->dom(e)];
                        if (auto w = cache.find(key)) {
                            cache.hits++;
                            fills->hit.push_back({ i, std::move(w) });
                        } else if (use_pre && (w = xc->pre.take(key))) {
                            fills->hit.push_back({ i, std::move(w) });
                        } else
                            fills->miss.push_back(i);
                    }

                    j.items = (int)(fills->hit.size() + fills->miss.size());
                };

                rd->cpu = [=](Job&, int k) {
                    const auto& y = xc->L[l];
                    if (k < (int)fills->hit.size()) {
                        auto& [i, w] = fills->hit[k];
                        uint8_t* dst = hs + (size_t)i * sb;
                        if (w)
                            memcpy(dst, w->data(), y.payload());
                        else
                            memcpy(dst, xc->preloaded(l, xr->e[first + i]), y.payload());
                        w.reset();
                        return;
                    }

                    // a miss through the DRAM cache (it stays there for the next steps and the promotions), each its own item
                    const int i = fills->miss[k - (int)fills->hit.size()];
                    auto w = xc->bundle(l, xr->e[first + i], true, true);
                    memcpy(hs + (size_t)i * sb, w->data(), y.payload());
                };

                edge(count, rd);
            }
            if (upp[h])
                edge(upp[h], rd);
            Job* up = add_job(s, m->g, K_COPY, l, 1);
            up->what = C_XIN;
            up->gpu = [=](Job& j, void* st) {
                CK(cudaMemcpyAsync(ds, hs, (size_t)nb * sb, cudaMemcpyHostToDevice, (cudaStream_t)st));
                CK(cudaMemcpyAsync(dmap, hmap, NE * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
                if (cp) {
                    const size_t xn = (*xps)[b].size();
                    memcpy(xph, (*xps)[b].data(), xn * 4);
                    CK(cudaMemcpyAsync(xpd, xph, xn * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
                }
                j.aux = (uint32_t)(nb * sb);
                xc->uploaded += j.aux;
            };

            edge(rd, up);
            if (cp)
                edge(plan_j, up);
            if (exq[h])
                edge(exq[h], up);
            if (!cp)   // non-CPU-planned fallback overwrites ppos / rows, so finish any remaining resident lots first
                flush_lots();
            else if (b > 0 && b % H == 0 && next_lot < nl)
                emit_lot(next_lot++);
            Job* ex = add_job(s, m->g, K_EXPERTS, l);
            ex->gpu = [=](Job&, void* st) {
                const auto q = (cudaStream_t)st;
                if (cp)   // longer steps reuse the resident lots' xq
                    m->moe(l, T, q, ds, nb, xa, dmap, xpd, (*xpu)[b], b == xfirst && T <= Model::MOE_T);
                else
                    m->moe(l, T, q, ds, nb, nr, dmap);
            };

            edge(up, ex);
            edge(prev, ex);
            upp[h] = up;
            exq[h] = ex;
            prev = ex;
        }

        flush_lots();
        if (prev != xj)
            edge(prev, cb);
        s->left += (int)(s->jobs.size() - before);
    }

    // One step of this wave, as glm::Pipe::plan's; with mtp the MTP pass after sampling, as qfn::Pipe::plan's
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = true, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        bool fresh = false;
        auto tok = make_shared<vector<int>>();
        auto img = make_shared<vector<const float*>>();
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = stages[0]->n2;
        M.nc = stages[0]->nc();
        M.nb = stages[0]->nbuf;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = g.sq->sbuf;
            M.ckpt[i] = g.draft >= 0 ? 0 : -1;   // with drafts: the state after each token but the last too
            g.p0 = p0;
            for (int k = 0; k < 3; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                M.pos[T + k] = M.rp[T + k][0] = M.rp[T + k][1] = M.rp[T + k][2] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                img->push_back(g.sq->erow(p0 + k));
            }

            M.poff[i] = M.npages;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), M.page + M.npages);
            M.npages += (int)g.sq->pages.size();
            g.lrow0 = M.nlog;
            for (int k = n - g.nlog; k < n; k++)
                M.lrow[M.nlog++] = T + k;
            tok->insert(tok->end(), g.tok.begin(), g.tok.end());
            T += n;
            nsample += g.sample;
            fresh |= g.fresh;
            if (g.prompt)
                s->prefill += n;
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

        Job* gate = nullptr;
        auto chained = [&](Job* j, int i) {
            if (after)
                after->after(i, j);
            if (sig) {
                Job* t = add_job(s, stages[0]->cpu, K_ROUTE, i < NL ? i : -1);
                t->prep = [sig, i](Job& t) {
                    t.items = 0;
                    sig->signal(i);
                };

                edge(j, t);
            }
        };

        if (after) {
            gate = add_job(s, stages[0]->cpu, K_ROUTE, -1);
            gate->prep = [](Job& j) { j.items = 0; };
            after->after(NL + 1, gate);
        }

        if (sig)   // no n-gram history: nothing waits on it
            sig->signal(NL + 2);

        // without an MTP pass the later step's waits for none
        auto no_mtp = [&] {
            if (sig)
                sig->signal(NL);
            return s;
        };

        auto copy = [&](Model& m, Copy what, int l, int dir, void* dst, const void* src, size_t n) {
            Job* j = add_job(s, m.g, K_COPY, l, dir);
            j->gpu = [dst, src, n](Job&, void* st) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, (cudaStream_t)st)); };
            j->aux = (uint32_t)n;
            j->what = what;
            return j;
        };

        auto gpu = [&](Model& m, Kind k, int l, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m.g, k, l, 0);
            j->gpu = [fn](Job&, void* st) { fn((cudaStream_t)st); };
            return j;
        };

        auto cpun = [&](Kind k, int l, int items, function<void(int)> fn) {
            Job* j = add_job(s, stages[0]->cpu, k, l);
            j->items = items;
            j->cpu = [fn](Job&, int i) { fn(i); };
            return j;
        };

        // per stage: the step's metadata and (new sequences) their state reset, ahead of its first compute job
        vector<vector<Job*>> pre(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
            if (fresh)
                pre[k].push_back(gpu(*m, K_LOAD, -1, [m, segs](cudaStream_t q) {
                    for (auto& g : *segs)
                        if (g.fresh)
                            m->reset(g.sq->slot, q);
                }));
        }

        auto enter = [&](Model* m, Job* j) {
            const size_t k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            for (Job* p : pre[k])
                edge(p, j);
            pre[k].clear();
        };

        // the embedding on IO workers, up to stage 0
        Model* m0 = stages[0];
        const int nr = (T + Model::ER - 1) / Model::ER;
        Job* emb = cpun(K_EMBED, -1, nr,
                        [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->R, m0->hR, (size_t)T * DR * 4);
        edge(emb, prev);

        int icap = 0;   // past the step's last position (attention's indexer)
        for (const Seg& g : sg)
            icap = std::max(icap, g.p0 + (int)g.tok.size());
        icap = (icap + 31) & ~31;   // (score rows on 128-byte lines)

        // a decode step of one stage, graphed, no prefill beside it: coalesced (Model::gpu_leg and bridge)
        const bool coal = stages.size() == 1 && T <= m0->graph_max && !after && !sig && !(m0->xrd && s->prefill >= m0->xc->min_prefill) &&
                          (m0->staged(T) || !m0->stage);
        Job* last_routing = nullptr;
        if (coal) {
            Model* m = stages[0];
            int nw = 0;
            for (CpuLane* c : m->xc->lane)
                nw += c->workers;
            int prev_leg = -1;
            Job* prev_cpu = nullptr;
            for (int l = 0; l < NL; l++) {
                if (is_moe(l) && !m->has_leg(l)) {
                    m->xc->n_hit += T * TOPK;
                    m->xc->n_all += T * TOPK;
                }
                if (!m->has_leg(l))
                    continue;
                Job* br = gpu(*m, prev_leg < 0 ? K_ROUTE : K_COMBINE, prev_leg < 0 ? l : prev_leg, [m, prev_leg, l, T](cudaStream_t q) {
                    m->run(l * 8 + 6, T, q, [=](cudaStream_t sq) { m->bridge(prev_leg, l, T, sq); });
                });
                enter(m, br);
                edge(prev, br);
                if (prev_cpu)
                    edge(prev_cpu, br);
                auto mo = make_shared<Model::Moe>();
                prev_cpu = cpu_experts(s, m, mo, l, T, br, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); });
                Job* gl = gpu(*m, K_QSA, l, [m, l, T](cudaStream_t q) {
                    m->run(l * 8 + 5, T, q, [=](cudaStream_t sq) { m->gpu_leg(l, T, sq); });
                });
                edge(br, gl);
                prev = gl;
                prev_leg = l;
            }
            Job* end = gpu(*m, prev_leg < 0 ? K_QSA : K_COMBINE, prev_leg < 0 ? NL - 1 : prev_leg, [m, prev_leg, T](cudaStream_t q) {
                m->run(NL * 8 + 5, T, q, [=](cudaStream_t sq) { m->bridge(prev_leg, NL, T, sq); });
            });
            enter(m, end);
            edge(prev, end);
            if (prev_cpu)
                edge(prev_cpu, end);
            prev = end;
        }
        // Opportunistic multi-layer NVMe prefetch into XCache::pre during idle IO windows (prefill >= 512 tokens only;
        // completely inactive on decode T = 1 and when pre.cap == 0; class-2 IO never delays active layer reads)
        XCache* pxc = stages[0]->xc;
        const size_t pre_cap = pxc->pre.cap.load(std::memory_order_acquire);
        int last_moe = -1;
        if (!coal && pre_cap > 0 && !pxc->full && !pxc->upload && s->prefill >= 512)
            for (int l = 0; l < NL; l++)
                if (is_moe(l) && at(l).xc->L[l].bytes && (int)at(l).xc->L[l].ex.size() < NE)
                    last_moe = l;

        shared_ptr<PreRun> pr;
        Job* pre_plan = nullptr;
        vector<Job*> pre_jobs;
        auto run_pre_item = [pxc](const shared_ptr<PreRun>& run) {
            return [pxc, run](Job&, int) {
                if (run->stop.load(std::memory_order_acquire))
                    return;
                const size_t n = pxc->pre.bytes.load(std::memory_order_acquire);
                uint64_t g = 0;
                auto b = pxc->pre.acquire(n, &g);
                if (!b)
                    return;
                int l = -1, e = -1;
                {
                    lock_guard lk(run->mu);
                    const int cl = run->cur_layer.load(std::memory_order_acquire);
                    if (run->next_l <= cl) {
                        run->next_l = cl + 1;
                        run->next_i = 0;
                    }
                    while (run->next_l <= run->last_moe && run->next_i >= run->cands[run->next_l].size()) {
                        run->next_l++;
                        run->next_i = 0;
                    }
                    if (run->next_l > run->last_moe) {
                        run->stop.store(true, std::memory_order_release);
                        return;
                    }
                    l = run->next_l;
                    e = run->cands[l][run->next_i++];
                }
                if (b->size() < pxc->L[l].payload() || l <= run->cur_layer.load(std::memory_order_acquire))
                    return;
                pxc->reading++;
                XCache::read_bundle(pxc->L[l], e, b->data());
                if (--pxc->reading == 0)
                    pxc->reading.notify_all();
                pxc->dram[pxc->dom(e)]->misses++;
                if (l >= run->cur_layer.load(std::memory_order_acquire))
                    pxc->pre.put((uint64_t)l * NE + e, std::move(b), g);
            };
        };
        auto emit_pre = [&](Job* trigger, int min_items) {
            Job* pf = add_job(s, pxc->io, K_LOAD, -1);
            pf->low = true;
            pf->prep = [pxc, pr, min_items](Job& j) {
                const int cap = (int)pxc->pre.cap.load(std::memory_order_acquire);
                if (cap <= 0 || pr->stop.load(std::memory_order_acquire)) {
                    j.items = 0;
                    return;
                }
                const int f = pxc->pre.free_count();
                j.items = std::clamp(std::max(f, min_items), 0, cap);
            };
            pf->cpu = run_pre_item(pr);
            edge(pre_plan, pf);
            if (trigger && trigger != pre_plan)
                edge(trigger, pf);
            pre_jobs.push_back(pf);
        };
        if (last_moe >= 0) {
            pr = make_shared<PreRun>();
            pr->last_moe = last_moe;
            pre_plan = add_job(s, stages[0]->cpu, K_ROUTE, -1);
            pre_plan->urgent = true;
            pre_plan->cpu = [pxc, pr](Job&, int) {
                if (pr->stop.load(std::memory_order_acquire))
                    return;
                if (pxc->pre_active.exchange(1, std::memory_order_acq_rel) != 0) {
                    pr->stop.store(true, std::memory_order_release);
                    return;
                }
                pxc->pre.clear();
                vector<uint8_t> in_dram((size_t)NL * NE, 0);
                for (auto& c : pxc->dram) {
                    lock_guard lk(c->mu);
                    for (const auto& kv : c->at)
                        if (kv.first < in_dram.size())
                            in_dram[kv.first] = 1;
                }
                vector<pair<double, int>> sc;
                sc.reserve(NE);
                bool any = false;
                for (int l = 0; l <= pr->last_moe; l++) {
                    const auto& y = pxc->L[l];
                    if (!is_moe(l) || !y.bytes || (int)y.ex.size() >= NE)
                        continue;
                    sc.clear();
                    {
                        lock_guard lk(pxc->rmu[l]);
                        for (int e = 0; e < NE; e++)
                            if (!pxc->on_gpu[l * NE + e].load(std::memory_order_relaxed) && !in_dram[(size_t)l * NE + e])
                                sc.push_back({ pxc->dram_score(l, e), e });
                    }
                    std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    pr->cands[l].reserve(sc.size());
                    for (const auto& kv : sc)
                        pr->cands[l].push_back(kv.second);
                    any |= !sc.empty();
                }
                if (!any)
                    pr->stop.store(true, std::memory_order_release);
                pr->owned.store(true, std::memory_order_release);
            };
            emit_pre(pre_plan, (int)pre_cap);
        }

        bool seen_moe = false;
        for (int l = 0; !coal && l < NL; l++) {
            Model* m = &at(l);
            if (pr && !is_moe(l) && seen_moe && l < last_moe)
                emit_pre(prev, (int)pre_cap);
            seen_moe |= is_moe(l);

            // stage boundary: the residual through this stage's pinned staging, bf16 packed into the stages' half scratch
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                const int rf = residual;
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l, [src, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)src->half, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)src->half : src->R, rb);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)m->half : m->R, m->hR, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, T](cudaStream_t q) { op_from_half((const uint16_t*)m->half, m->R, (size_t)T * DR, true, q); });
                    unpack->what = C_RESIDUAL;
                    enter(m, unpack);
                    edge(up, unpack);
                    prev = unpack;
                }
                if (src->l0 == 0) {
                    Job* p0 = add_job(s, stages[0]->cpu, K_PLAN, l);
                    p0->cpu = [s](Job&, int) {
                        s->past0 = true;
                        g_inbox.wake();
                    };

                    edge(down, p0);
                }
            }

            // a MoE block's routing and ldown ahead of its mixer: its CPU leg overlaps the mixer, the shared expert and
            // the resident experts
            Job* cpu_sum = nullptr;
            Job* xj = nullptr;                       // the prefill stream's join: the resident experts (or lot 0) done, the routing known
            int xnl = 0;                             // > 1: interleave resident lots 1 .. xnl - 1 with stream waves on m->g
            auto cbh = make_shared<Job*>(nullptr);   // the combine, for the stream's jobs made while the step runs
            if (is_moe(l)) {
                const bool leg = (int)m->xc->L[l].ex.size() < NE;
                const bool host = leg && m->staged(T);
                Job* prt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) {
                    m->run(l * 8 + 4, T, q, [=](cudaStream_t sq) { m->pre_route(l, T, sq, m->staged(T)); });
                });
                enter(m, prt);
                edge(prev, prt);
                if (last_routing && last_routing->lane == prt->lane)
                    edge(last_routing, prt);
                if (!leg) {
                    m->xc->n_hit += T * TOPK;
                    m->xc->n_all += T * TOPK;
                } else {
                    const bool do_stream = m->xrd && !m->xc->L[l].ex.empty() && s->prefill >= m->xc->min_prefill;
                    Job* to_cpu = prt;
                    Job* to_cpu_zl = prt;
                    if (!host) {
                        to_cpu = add_job(s, m->g, K_COPY, l, 2);
                        to_cpu->what = C_TO_CPU;
                        to_cpu->gpu = [m, l, T, do_stream](Job&, void* st) {
                            const size_t A = (size_t)T * TOPK, o = l * Model::a2();
                            CK(cudaMemcpyAsync(m->hids + o, m->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            CK(cudaMemcpyAsync(m->hwts + o, m->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            CK(cudaMemcpyAsync(m->hpos + o, m->pos, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            if (!do_stream)
                                CK(cudaMemcpyAsync(m->hxf, m->zl, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        };
                        to_cpu->aux = (uint32_t)((size_t)T * (3 * TOPK + (do_stream ? 0 : DL)) * 4);
                        edge(prt, to_cpu);
                        if (do_stream) {
                            // copy zl in a second job so count starts streaming experts as soon as the routing tables land
                            to_cpu_zl = add_job(s, m->g, K_COPY, l, 2);
                            to_cpu_zl->what = C_TO_CPU;
                            to_cpu_zl->gpu = [m, T](Job&, void* st) {
                                CK(cudaMemcpyAsync(m->hxf, m->zl, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                            };
                            to_cpu_zl->aux = (uint32_t)((size_t)T * DL * 4);
                            edge(to_cpu, to_cpu_zl);
                        } else {
                            to_cpu_zl = to_cpu;
                        }
                        last_routing = to_cpu_zl;
                    }

                    auto mo = make_shared<Model::Moe>();
                    int nw = 0;
                    for (CpuLane* c : m->xc->lane)
                        nw += c->workers;
                    Job* rd_trig = to_cpu;
                    if (do_stream) {
                        // the prefill's stream: the routing in a job of its own (count), which adds the stream's jobs. Short prompt
                        // steps (<= 2 * MOE_T) leave the GPU idle while CPU experts saturate on medium misses, so halve
                        // expert_prefill_rows there
                        int rows = m->xc->prefill_rows ? m->xc->prefill_rows : m->xc->min_rows;
                        if (m->xc->prefill_rows && T <= 2 * Model::MOE_T)
                            rows = std::max(m->xc->min_rows, rows / 2);
                        const int cand_nl = !m->xc->L[l].ex.empty() && T > Model::MOE_T && T > m->graph_max
                                                ? (T * TOPK + (int)Model::am() - 1) / (int)Model::am()
                                                : 0;
                        xnl = cand_nl > 1 ? cand_nl : 0;
                        Job* count = add_job(s, m->cpu, K_ROUTE, l);
                        count->urgent = true;
                        edge(to_cpu, count);
                        if (xnl > 1) {
                            // keep the join on m->g so ex[0] launches right behind lot 0 on stream 0 without a CPU hop
                            xj = gpu(*m, K_ROUTE, l, [](cudaStream_t) {});
                        } else {
                            xj = add_job(s, m->cpu, K_ROUTE, l);
                            xj->prep = [](Job& j) { j.items = 0; };
                        }
                        edge(count, xj);
                        count->cpu = [=, this](Job&, int) {
                            if (pr) {
                                pr->cur_layer.store(l, std::memory_order_release);
                                if (l >= pr->last_moe)
                                    pr->stop.store(true, std::memory_order_release);
                                if (l > 0 && pr->owned.load(std::memory_order_acquire))
                                    pxc->pre.purge_upto(l - 1, NE);
                            }
                            auto xr = make_shared<Model::Stream>();
                            m->routing(*mo, l, T, nw, false, rows, xr.get(), false);
                            stream_experts(s, m, l, T, xr, count, xj, *cbh, xnl, pr);
                        };

                        // the CPU experts' inputs in a job of their own: count releases the stream's reads first
                        Job* inputs = add_job(s, m->cpu, K_ROUTE, l);
                        inputs->cpu = [m, mo, l, T](Job&, int) { m->routing_inputs(*mo, l, T); };
                        edge(count, inputs);
                        if (to_cpu_zl != to_cpu)
                            edge(to_cpu_zl, inputs);
                        rd_trig = inputs;
                        cpu_sum = cpu_experts(s, m, mo, l, T, inputs, [] {}, pr);
                    } else
                        cpu_sum = cpu_experts(
                            s, m, mo, l, T, to_cpu,
                            [=] {
                                if (pr) {
                                    pr->cur_layer.store(l, std::memory_order_release);
                                    if (l >= pr->last_moe)
                                        pr->stop.store(true, std::memory_order_release);
                                    if (l > 0 && pr->owned.load(std::memory_order_acquire))
                                        pxc->pre.purge_upto(l - 1, NE);
                                }
                                m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill);
                            },
                            pr);
                    if (pr && l < last_moe) {
                        // queued behind this layer's active q[1] reads: fills idle IO during CPU compute and tail
                        emit_pre(rd_trig, (int)pre_cap);
                        if (cpu_sum)
                            emit_pre(cpu_sum, (int)pre_cap / 2);
                    }
                }
                prev = prt;
            }

            Job* mix = gpu(*m, K_QSA, l,
                           [m, l, T, icap](cudaStream_t q) { m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq, icap); }); });
            enter(m, mix);
            edge(prev, mix);
            chained(mix, l);
            prev = mix;
            if (FFNS[l] == '.')
                continue;

            Job* rt =
                gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq); }); });
            edge(mix, rt);

            Job* gx = nullptr;
            if (is_moe(l) && !m->xc->L[l].ex.empty()) {
                if (xnl > 1)
                    gx = gpu(*m, K_EXPERTS, l, [m, l, T, xnl](cudaStream_t q) { m->moe_lot(l, T, q, 0, xnl); });
                else
                    gx = gpu(*m, K_EXPERTS, l,
                             [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->moe(l, T, sq); }); });
                edge(rt, gx);
                if (xj)
                    edge(gx, xj);   // the stream adds to yg after the resident experts (or lot 0) wrote it
            }

            Job* cb = gpu(*m, K_COMBINE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);
            if (xj)
                edge(xj, cb);
            *cbh = cb;
            prev = cb;
        }

        if (pr) {
            Job* pre_end = add_job(s, stages[0]->cpu, K_COMBINE, -1);
            pre_end->urgent = true;
            pre_end->cpu = [pxc, pr](Job&, int) {
                if (pr->owned.load(std::memory_order_acquire)) {
                    pxc->pre.clear();
                    pxc->pre_active.store(0, std::memory_order_release);
                }
            };
            edge(prev, pre_end);
            edge(pre_plan, pre_end);
            for (Job* pf : pre_jobs)
                edge(pf, pre_end);
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling
        Model* h = &last();
        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);

        // the followed sequence's last rows of the residual to g_mind, ahead of the head, there as its read before the norm
        // (Residual view)
        if (const uint32_t id = g_mind.id; id && h->hmind) {
            int r = 0;
            for (const Seg& g : sg) {
                r += (int)g.tok.size();
                if (g.sq->id != id)
                    continue;

                const int n = std::min((int)g.tok.size(), Mind::STEP), a = r - n;
                Job* down = gpu(*h, K_HEAD, -1, [h, a, n](cudaStream_t q) {
                    CK(cudaMemcpyAsync(h->hmind, h->R + (size_t)a * DR, (size_t)n * DR * 4, cudaMemcpyDeviceToHost, q));
                });
                edge(prev, down);
                prev = down;
                Job* put = add_job(s, stages[0]->cpu, K_HEAD, -1);
                put->cpu = [h, tok, id, a, n](Job&, int) {
                    vector<float> x((size_t)n * D);
                    h->mix(h->hmind, x.data(), n);
                    g_mind.put(id, h->hm->pos + a, tok->data() + a, x.data(), n);
                };
                edge(down, put);
                break;
            }
        }

        // FB_MIND_DUMP=<file>: every row's read before the norm appended, int32 position, token, slot, then D f32, as the dense
        // models' (fitting Residual view's maps)
        if (static const char* dump = getenv("FB_MIND_DUMP"); dump) {
            Job* dj = add_job(s, stages[0]->cpu, K_HEAD, -1);
            dj->cpu = [h, tok, T](Job&, int) {
                vector<float> r((size_t)T * DR), v((size_t)T * D);
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(h->g->device));
                CK(cudaMemcpy(r.data(), h->R, r.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaSetDevice(d0));
                h->mix(r.data(), v.data(), T);
                static std::mutex mu;
                lock_guard lk(mu);
                if (FILE* f = fopen(dump, "ab")) {
                    for (int t = 0; t < T; t++) {
                        const int32_t q[3] = { h->hm->pos[t], (*tok)[t], h->hm->slot[t] };
                        fwrite(q, 4, 3, f);
                        fwrite(v.data() + (size_t)t * D, 4, D, f);
                    }
                    fclose(f);
                }
            };
            edge(prev, dj);
            prev = dj;
        }

        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog, cand](cudaStream_t q) {
                if (cand)
                    h->run(NL * 8 + 6, nlog, q, [=](cudaStream_t sq) { h->head_cand(nlog, sq); });
                else
                    h->run(NL * 8, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); });
            });
            edge(prev, hd);
            Job* logits_d2h;
            if (cand) {
                logits_d2h = add_job(s, h->g, K_COPY, -1, 2);
                logits_d2h->what = C_LOGITS;
                logits_d2h->aux = (uint32_t)(nlog * (2 * Model::CCAP + 1) * 4);
                logits_d2h->gpu = [h, nlog](Job&, void* q) {
                    const size_t n = (size_t)nlog * Model::CCAP * 4;
                    CK(cudaMemcpyAsync(h->hccnt, h->ccnt, (size_t)nlog * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcval, h->cval, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcidx, h->cidx, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                };
            } else {
                logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
            }
            edge(hd, logits_d2h);
            if (!nsample)
                return no_mtp();

            prev = logits_d2h;
        }

        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx, cand](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return (const float*)h->hlogits + (size_t)(g.lrow0 + k) * NV; };
            auto ban = [&](const float* lo, int k) {
                return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out);
            };
            auto draw = [&](int k) {
                return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng);
            };

            if (g.draft >= 0) {   // speculative: each row sampled as usual, a draft kept only if it comes out
                g.out = draw(0);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(draw(k));
                g.acc = (int)g.outs.size();
                if (g.acc >= 2)
                    g.out2 = g.outs[1];
            } else {
                g.out = draw(g.nlog - 1);
            }
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);
        if (!h->has_mtp || !mtp)
            return no_mtp();

        // the MTP pass (Model::mtp_meta's rows), then the drafts to their segments: the chain's while the draft head is sure
        // enough of each
        Job* mtp_in = add_job(s, h->xc->io, K_MTP, -1);
        mtp_in->cpu = [h, segs](Job&, int) { h->mtp_meta(*segs); };
        edge(smp, mtp_in);
        Job* mtp_up = add_job(s, h->g, K_COPY, -1, 1);
        mtp_up->what = C_MTP;
        mtp_up->gpu = [h](Job&, void* q) {
            const auto st = (cudaStream_t)q;
            CK(cudaMemcpyAsync(h->mm, h->hmm, meta_bytes(*h->hmm), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->mrow, h->hmrow, (size_t)h->mtp_rows * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->me, h->hme, (size_t)h->mtp_rows * D * 4, cudaMemcpyHostToDevice, st));
            for (int lv = 0; lv < h->mtp_levels && h->mtp_drafts; lv++)
                CK(cudaMemcpyAsync(h->mq + lv, h->hmq + lv, meta_bytes(h->hmq[lv]), cudaMemcpyHostToDevice, st));
        };

        mtp_up->aux = (uint32_t)(meta_bytes(M) + (size_t)T * (D + 1) * 4);
        edge(mtp_in, mtp_up);
        Job* mtp_run = gpu(*h, K_MTP, -1, [h](cudaStream_t q) {
            if (h->mtp_rows)
                h->run(h->mtp_key(), h->mtp_rows, q, [h](cudaStream_t st) { h->mtp_layer(st); });
        });

        edge(mtp_up, mtp_run);
        chained(mtp_run, NL);
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h](Job&, void* q) {
            if (!h->mtp_drafts)
                return;
            const size_t n = (size_t)LMAX * (h->mtp_levels - 1) + h->mtp_drafts;   // every level's
            CK(cudaMemcpyAsync(h->hdids, h->dids, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            if (h->mtp_levels > 1)
                CK(cudaMemcpyAsync(h->hdprob, h->dprob, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };

        edge(mtp_run, drafts);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);
        to_segs->cpu = [h, segs](Job&, int) {
            for (Seg& g : *segs) {
                if (g.mfull < 0)
                    continue;
                g.mdraft = h->hdids[g.mfull];
                g.mmore.clear();
                for (int lv = 1; lv <= g.mchain && h->hdprob[lv * LMAX + g.mfull] >= qfn::mtp_min_p; lv++)
                    g.mmore.push_back(h->hdids[lv * LMAX + g.mfull]);
            }
        };

        edge(drafts, to_segs);
        return s;
    }
};

}   // namespace m5n
