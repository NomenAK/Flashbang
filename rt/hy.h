#pragma once
// Hy4.1 Flash (HY, llama.cpp's hy_v4_flash) on the runtime, with GLM's machinery (rt/glm.h): pipeline stages by layer range,
// the hottest experts resident and the misses on the CPU, Engram rows on the IO lane, one step per wave of segments. The
// forward pass (RUNTIME.md 2.10):
//   R_c = E[tok] (4 streams); per layer: Engram (layers 1, 11, 21, 31) into R, then attention and FFN, each between its
//   hyper-connection read and write. A sublayer's coefficients (pre, post) come from R; its input is RMSNorm(sum_c pre_c R_c),
//   its output y goes back as R_c += post_c RMSNorm(y). logits = W_out RMSNorm(sum_c pre_c R_c), with coefficients of its own
//   attention: gated MLA over one 512-wide latent (K = V) and a 64-wide rotary key beside it; a head's q (192 | 64 rotary) has
//   W_k_b absorbed into it, W_v_b applied to its output; scores / 16, a learned sink per head, a sigmoid gate on the output.
//   12 sparse layers (32 heads): a query sees every position while it has up to 511 complete pools of 4 before its own, else
//   the 511 its indexer scores best and its own pool; the other 30 (64 heads): the last 512 positions
//   FFN: dense SwiGLU in layer 0; then 16 of 512 experts by sigmoid scores with a bias, in a latent of 1536 between two
//   projections, their SwiGLU clamped at 10, plus a shared expert at full width
// The DFly2.1 drafter (the package's mtp part): five plain transformer blocks over DS rows, the sampled token's embedding fused
// with the model's last hidden state and then mask tokens. A block's attention reads the K and V of one of the model's sparse
// layers (25, 29, 33, 37, 41, on the GPU that holds it) at the picks of the last kept token, and its own rows'. Its head's
// logits get a low-rank correction from each row's hidden state and the draft before it; a draft's confidence is its chance.
// The state of a slot: per window layer the last rows of its latents, per sparse layer the last positions' pool inputs (rings
// of HY_RING); a KV page holds each sparse layer's latents and pooled keys of its 128 positions.
#include "qfn.h"
#include "hy_ops.h"
#include "../model/hy-4.1-flash.h"

namespace hy {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, DL>;   // (layer 0: none); bundles in the latent

inline int &TMAX = step_tokens, &LMAX = step_rows;   // tokens, logit rows a step
constexpr int PT = MT;                // tokens a pass of a longer step (at most HY_RING - 511)
constexpr int QC = 16;                // indexer queries a pass (its score rows)
inline int& CTX = context_tokens;

constexpr int heads(int l) { return is_attn(l) ? AHS : AHW; }

// One wave's view of one pipeline stage, as qfn::Model's: layers l0 .. l1 - 1 on one GPU
struct Model {
    struct Layer {
        Wt attn_norm, attn_post, ffn_norm, ffn_post;
        Wt hc_fn[2], hc_base[2], hc_scale[2];   // hyper-connection coefficients of the attention and of the FFN
        Wt q_a, q_norm, q_b, kv, kv_norm;       // low-rank q, the latent and rotary key
        Wt kb, vb, sinks, og, wo;               // the absorbed k and v halves, sinks, the output's gate and projection
        Wt ik, ik_norm, iv, ig, ape, ip_norm, iq, iproj;   // the indexer: keys, pool values and gates, their positions, the
                                                           // pooled keys' norm, q, head weights
        Wt gate, up, down;                      // layer 0's FFN
        Wt router, bias, ldown, lup;            // routing, its selection bias, the latent's projections
        Wt sh_gate, sh_up, sh_down;             // shared expert
        Wt ekv, ekv_b, egate, enorm, egamma, ehs;   // Engram: key | value projection, gate, row norms, value scale, stream biases
        Edit mix_edit, sh_edit, ffn_edit, eng_edit;   // the abliteration's edits of the attention's, the shared expert's (layer 0:
                                                      // the FFN's), the routed experts' and the Engram value's output
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int nslot = 1;
    int npage = 32;

    // hyperparameters
    float eps = 1e-5f, heps = 1e-6f, mag = 2;   // RMSNorm, hyper-connections
    float eeps = 1.1920929e-7f;                 // the Engram's norms
    float clamp = 10, rscale = 4;               // SwiGLU clamp, routing weight scale
    int eng[NL];                                // a layer's Engram module (-1: none)
    int elayer[NG] = {};
    uint64_t emult[NG][3] = {}, eoff[NG][NGH] = {}, evs[NG][NGH] = {};   // Engram hash: multipliers, first row and rows a head
    int epad = 0;                               // the compressed id that fills n-grams before the start
    vector<int> tmap;                           // token -> compressed id

    Layer L[NL];
    Layer DF[NDF];          // the drafter's blocks whose target layer is on this stage
    Wt out_norm, out, hh_fn, hh_base, hh_scale;   // the head's, with its hyper-connection coefficients
    vector<float> cfn;                            // those in host memory: fn [4][DR], base, scale (Residual view)

    struct Dfly {               // the last stage's part of the drafter
        Wt eh, en, hn, g[3];    // the fusion: projection, norms, gates
        Wt norm, out;
        Wt lgate, lup, ldown, lout, lhn, len, lscale;   // the logit correction
        Wt cw, cb;              // the confidence head
    } dw;

    // ---- device workspace (this wave's), rows of up to PT + 2 tokens; the residual, the FFN's coefficients, the latent and its
    // sum, ys, the Engram rows, the routing and the drafter's picks: of up to tm + 2
    float* R;               // the residual: 4 streams of D a token
    float *mixa, *mixf;     // the attention's and the FFN's coefficients, MIX a token
    float* raw;             // the coefficients' projection
    float *x, *y;           // a sublayer's input and output
    float *qr, *q, *qa;     // q's low rank, q, q absorbed (and its rotary dims)
    float *lat;             // the latents and rotary keys
    float *ikb, *ivb, *igb; // index keys, pool values, pool gates
    float *iq, *iw, *isc;   // the indexer's q, head weights, score rows (QC of the context's pools)
    int* sel;               // each query's pools (ITOP)
    float *o, *ov, *og, *part;   // the heads' latent outputs, their values, their gates, the attention's split sums
    float* lg;              // router logits
    int* ids;
    float* wts;
    int *pos, *ng, *gslot, *goff, *rows, *tiles, *nmiss;
    float *xf, *zl, *hg, *hu, *ys;   // the FFN input, the experts' latent input, the shared expert (layer 0: its FFN)
    float *gu, *hh, *yd, *zs, *yl;   // the resident experts, the latent sum, its projection up
    float* e[NG] = {};          // Engram rows of its modules on this stage (NGH x ED a token)
    float* ekvb;
    float *Rg, *xh;             // the head's rows
    float* logits = nullptr;
    float* dx = nullptr;        // the drafter's hidden rows
    int* dsel[NDF] = {};        // the picks of its target layers on this stage
    Meta* dmd = nullptr;        // its rows (s0: a segment's source row in the step)
    float *dlow = nullptr, *ddelta = nullptr, *dconf = nullptr;   // the logit correction's low rank and logits; confidences
    int *did = nullptr, *drow = nullptr;                          // [segment][DS + 1] tokens; its row in xh
    const uint8_t* embq = nullptr;                                // token_embd's Q8_0 rows in mapped host memory
    float* rf;                  // rotary frequencies: [0, 32) sparse layers, [32, 64) window layers
    Meta* md;
    CuAct act{};

    // a step of more than PT tokens (a prompt's) runs attention, routing and the shared expert in passes of PT, and the routed
    // experts by lots the CPU plans from the whole step's routing: of up to a2() rows, whole experts where they fit, so each
    // expert's weights are read about once. The stream (expert_policy hybrid): its misses of many rows go to the GPU, XRB at a
    // time through the XRH parts of a ring, not to the CPU (xr_bytes: a ring slot, 0: no stream)
    static constexpr int XRB = 8, XRH = 12;
    struct Lot {
        int at, nb, nr, nu;   // its plan in xpd: [ng][slot: nb][off: nb + 1][row's token: nr][(assignment, row): nr][tok: nr][start: nr + 1]
    };
    struct Part {             // of the ring
        vector<int> e;
        vector<Lot> lots;
        int on;               // the stage whose GPU runs it
        std::array<fio::BlobLru::Blob, XRB> pinned;   // per expert: its bundle where the DRAM cache's is pinned (uploaded in place)
    };
    struct Long {
        vector<Lot> res;      // the resident experts'
        vector<Part> parts;
        bool streamed[NE] = {};
        int ahead = 0;        // the first parts: chosen and uploaded while the layer before ran
        int n = 0;            // the plans' ints
        int nx = 0, nr = 0;   // experts streamed once routed, the CPU's rows
        uint64_t t0 = 0;      // when both started
        vector<Job*> last;       // per stage: what its next part runs after
        Job* plan = nullptr;     // the plan's upload to the layer's stage
        vector<Job*> out;        // per stage: what waits for its last part (its layer's: the combine)

        Long() { parts.reserve(NE / XRB + 2 + XRH); }   // (parts are read while others are added)
    };
    struct Ring {   // a step's, over its layers: the next part, and what last used each (its layer, the layer it was added at)
        int at = 0;
        Job *up[XRH] = {}, *ex[XRH] = {};
        int l[XRH], by[XRH];
        Ring() { std::fill(l, l + XRH, -1); }
    };
    struct LongStep {
        vector<Long> l;
        vector<Ring> ring;   // per stage: every stage's GPU streams for every layer
    };
    // measured, in ns: an expert streamed to a GPU, a row of one on the CPU (each running beside the other); 0: not yet
    static inline atomic<float> cost_x[16], cost_r;
    static void learn(atomic<float>& c, float v) {
        const float o = c.load();
        c.store(o ? o + 0.25f * (v - o) : v);
    }
    static inline size_t xr_bytes = 0;
    uint8_t *xrd = nullptr, *xrh = nullptr;   // the ring and its pinned staging (4096-aligned slots)
    int *xpd = nullptr, *xph = nullptr;       // a layer's plans
    int *rslot = nullptr, *hslot = nullptr;   // the resident experts' slots as the step routed (promotions move them)
    CuAct xq{};                               // the step's latent, quantized
    int tm = TMAX;   // this wave's longest step (PT: a wave without long steps)
    size_t at() const { return (size_t)(tm + 2) * TOPK; }   // routing entries a layer
    size_t xpn() const { return 5 * at() + 16 * NE; }

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;
    float *temp = nullptr, *htemp = nullptr;                              // a row's temperature
    double *zpart = nullptr, *mass = nullptr, *hmass = nullptr;           // its hy_mass

    // ---- the sequence state of nslot slots (wave 0's; strides in elements)
    void* ring = nullptr;    // [slot][window layer][HY_RING][AK], then [sparse layer][value, gate][HY_RING][ID], format kvt
    int* rpr = nullptr;      // [sparse layer][slot][HY_RING][3]: the positions' rotary axes (a pool may begin a step earlier)
    void* kvp = nullptr;     // [sparse layer][page][HY_PAGE], format kvt
    int kvt = KV_F16;
    int sfmt = 2, n2 = 0, nbuf = 2;   // (QFN's: no recurrent state)
    size_t sR = 0;           // ring elements a slot
    bool has_mtp = false;
    vector<int> dvoc;

    // ---- pinned host staging
    float* hR;    // the residual: the embedding, or the previous stage's
    float* he[NG] = {};
    float* hxf;   // the CPU experts' input rows (the latent)
    float* hyr;   // their sum (mapped: the combine reads it)
    float* hlogits = nullptr;
    float* hmind = nullptr;   // rows of the residual for Residual view (last stage)
    float* hwts;
    int *hids, *hpos;
    Meta* hm;
    Meta* hdm = nullptr;        // the drafter's (last stage): its rows, inputs, tokens, confidences
    float *hdx = nullptr, *hdconf = nullptr;
    int *hdid = nullptr, *hdrow = nullptr;

    int graph_max = 16;
    GraphCache graphs;

    static constexpr int ER = 16;                      // embedding and Engram rows per work item
    static constexpr int MMA_T = 64;                   // tokens a step from which the experts run on the tensor cores
    static size_t a2() { return (size_t)(PT + 2) * TOPK; }   // the experts' rows a pass or lot
    static constexpr int RC = 8;                       // the CPU sum in RC column chunks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {
        std::fill(eng, eng + NL, -1);
        layout(t.model);
    }

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    // the Engram hash from the package
    void layout(const fbr::Model& m) {
        auto list = [&](const string& k) {
            vector<int64_t> v;
            for (auto& s : m.hp.at("hy_v4_flash.ple." + k))
                v.push_back(std::stoll(s));
            return v;
        };

        const auto el = list("layers"), mu = list("layer_multipliers"), of = list("head_offsets"), vs = list("head_vocab_sizes");
        for (int i = 0; i < NG; i++) {
            elayer[i] = (int)el.at(i);
            eng[elayer[i]] = i;
            for (int k = 0; k < 3; k++)
                emult[i][k] = (uint64_t)mu.at(i * 3 + k);
            for (int k = 0; k < NGH; k++) {
                eoff[i][k] = (uint64_t)of.at(i * NGH + k);
                evs[i][k] = (uint64_t)vs.at(i * NGH + k);
            }
        }
    }

    int g_dev() const { return g->device & 15; }
    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    int natt() const { return attn_before(l1) - attn_before(l0); }
    bool drafts(int b) const { return has_mtp && DFT + 4 * b >= l0 && DFT + 4 * b < l1; }   // the drafter's block b runs here
    int nwin() const { return l1 - l0 - natt(); }

    static constexpr size_t RW = (size_t)HY_RING * AK, RS = (size_t)HY_RING * 2 * ID;   // a layer's ring elements a slot

    // layer l's ring in slot 0
    void* ring_of(int l) const {
        const int a = attn_before(l) - attn_before(l0);
        return (uint8_t*)ring + (is_attn(l) ? nwin() * RW + a * RS : (l - l0 - a) * RW) * kv_bytes(kvt);
    }

    void sizes() { sR = nwin() * RW + natt() * RS; }

    template <class F> void state_buffers(F dv) {
        sizes();
        ring = dv((nslot * sR * kv_bytes(kvt) + 3) / 4, "Window latents and pool inputs");
        rpr = (int*)dv((size_t)natt() * nslot * HY_RING * 3 + 1, "Rotary positions");
        kvp = dv(((size_t)natt() * npage * HY_PAGE * kv_bytes(kvt) + 3) / 4 + 1, "KV cache: latents and index keys");
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sizes();
        ring = w0.ring;
        rpr = w0.rpr;
        embq = w0.embq;
        kvp = w0.kvp;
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
        const size_t T2 = PT + 2, S2 = tm + 2;
        const int H = nwin() ? AHW : AHS;
        R = dv(S2 * DR, "workspace: R");
        mixa = dv(T2 * MIX, "workspace: mixa");
        mixf = dv(S2 * MIX, "workspace: mixf");
        raw = dv(T2 * MIX, "workspace: raw");
        x = dv(T2 * D, "workspace: x");
        y = dv(T2 * D, "workspace: y");
        qr = dv(T2 * QR, "workspace: qr");
        q = dv(T2 * H * QH, "workspace: q");
        qa = dv(T2 * H * AK, "workspace: qa");
        lat = dv(T2 * AK, "workspace: lat");
        o = dv(T2 * H * AD, "workspace: o");
        ov = dv(T2 * H * VH, "workspace: ov");
        og = dv(T2 * H * VH, "workspace: og");
        part = dv(HY_PART, "Attention split sums");
        if (natt()) {
            ikb = dv(T2 * ID, "workspace: ik");
            ivb = dv(T2 * ID, "workspace: iv");
            igb = dv(T2 * ID, "workspace: ig");
            iq = dv(T2 * IH * ID, "workspace: iq");
            iw = dv(T2 * IH, "workspace: iw");
            isc = dv((size_t)QC * (CTX / POOL), "Indexer scores");
            sel = (int*)dv(T2 * ITOP, "workspace: sel");
        }
        lg = dv(T2 * NE, "workspace: lg");
        xf = dv(T2 * D, "workspace: xf");
        zl = dv(S2 * DL, "workspace: latent");
        const size_t nh = std::max(T2 * (l0 < NDENSE ? DFF : FF), has_mtp ? (size_t)LMAX * DFDF : 0);
        hg = dv(nh, "workspace: hg");
        hu = dv(nh, "workspace: hu");
        ys = dv(S2 * D, "workspace: ys");
        zs = dv(S2 * DL, "workspace: latent sum");
        yl = dv(T2 * D, "workspace: latent up");
        for (int i = 0; i < NG; i++)
            if (elayer[i] >= l0 && elayer[i] < l1)
                e[i] = dv(S2 * NGH * ED, "workspace: Engram rows");
        ekvb = dv(T2 * (NB + 1) * D, "workspace: Engram kv");
        rf = dv(RD, "Rotary frequencies");
        if (has_mtp) {
            dx = dv(LMAX * (size_t)D, "DFly: hidden rows");
            dmd = (Meta*)dv(sizeof(Meta) / 4, "DFly: draft rows");
            for (int b = 0; b < NDF; b++)
                if (drafts(b))
                    dsel[b] = (int*)dv(S2 * ITOP, "DFly: picks");
            if (l1 == NL) {
                const size_t nd = LMAX / DS;
                dlow = dv(nd * DLR, "DFly: logit correction");
                ddelta = dv(nd * NV, "DFly: logit correction");
                dconf = dv(nd * DS, "DFly: drafts");
                did = (int*)dv(nd * (DS + 1), "DFly: drafts");
                drow = (int*)dv(nd, "DFly: drafts");
            }
        }
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            Rg = dv(LMAX * (size_t)DR, "workspace: Rg");
            xh = dv(LMAX * (size_t)D, "workspace: xh");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            temp = dv(LMAX, "Sampling candidates");
            zpart = (double*)dv(LMAX * HY_ZB * 4, "Sampling candidates");
            mass = (double*)dv(LMAX * 2, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        constexpr size_t AQN = std::max({ AHW * VH, DFF, NGH * ED, TOPK * FF });   // the widest quantized input a token
        act.q = (int8_t*)dv(T2 * AQN / 4, "workspace: act.q");
        act.s = dv(T2 * AQN / 32, "workspace: act.s");
        act.m = dv(T2 * AQN / 16, "workspace: act.m");
        const size_t A2 = a2();
        wts = dv(at(), "workspace: wts");
        gu = dv(A2 * 2 * FF, "Expert gate/up rows");
        hh = dv(A2 * FF, "Expert hidden rows");
        yd = dv(A2 * DL, "Expert output rows");
        ids = (int*)dv(at(), "workspace: ids");
        pos = (int*)dv(at(), "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        tiles = (int*)dv(cu_mma_tiles_ints(NE, A2), "workspace: tiles");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        nmiss = (int*)dv(1, "workspace: nmiss");
        if (tm > PT) {
            xq.q = (int8_t*)dv(S2 * DL / 4, "workspace: xq");
            xq.s = dv(S2 * DL / 32, "workspace: xq");
            xq.m = dv(S2 * DL / 16, "workspace: xq");
            xpd = (int*)dv(xpn(), "workspace: lots");
            rslot = (int*)dv(NE, "workspace: rslot");
            if (xr_bytes)
                xrd = (uint8_t*)dv(XRH * XRB * xr_bytes / 4, "Expert stream ring");
        }
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
    }

    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    size_t pinned_bytes(bool last) const {
        const size_t T2 = tm + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 4) + (g_mind.wanted() ? Mind::STEP * (size_t)DR : 0) + sizeof(Meta) / 4 + LMAX * (size_t)(D + 4) : 0;
        const size_t lots = tm > PT ? (xpn() + NE * NL) * 4 + XRH * XRB * xr_bytes + 8192 : 0;
        return (T2 * (DR + DL * 2 + NG * NGH * ED + 3 * TOPK * NL) + head) * 4 + sizeof(Meta) + lots + (4u << 20);
    }

    void attention_weights(Layer& lw, const string& b) {
        lw.q_a = w(b + "attn_q_a.weight");
        lw.q_norm = w(b + "attn_q_a_norm.weight");
        lw.q_b = w(b + "attn_q_b.weight");
        lw.kv = w(b + "attn_kv_a_mqa.weight");
        lw.kv_norm = w(b + "attn_kv_a_norm.weight");
        lw.kb = w(b + "attn_k_b.weight");
        lw.vb = w(b + "attn_v_b.weight");
        lw.sinks = w(b + "attn_sinks.weight");
        lw.og = w(b + "attn_gate.weight");
        lw.wo = w(b + "attn_output.weight");
        lw.attn_post = w(b + "post_attention_norm.weight");
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        const string A = "hy_v4_flash.";
        eps = (float)m.hpf(A + "attention.layer_norm_rms_epsilon");
        heps = (float)m.hpf(A + "hyper_connection.epsilon");
        mag = (float)m.hpf(A + "hyper_connection.magnitude");
        rscale = (float)m.hpf(A + "expert_weights_scale");
        clamp = std::stof(m.hp.at(A + "swiglu_clamp_exp").back());   // (one a layer or one for all)
        epad = (int)m.hpi(A + "engram.pad_token_id");
        if (!share) {
            const auto& tm = m.hp.at(A + "engram.token_map");
            tmap.resize(tm.size());
            for (size_t i = 0; i < tm.size(); i++)
                tmap[i] = std::stoi(tm[i]);
        } else {
            tmap = share->tmap;
        }
        epad = epad < (int)tmap.size() ? tmap[epad] : 0;

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.ffn_post = w(b + "post_ffw_norm.weight");
            lw.hc_fn[0] = w(b + "hc_attn_fn.weight");
            lw.hc_base[0] = w(b + "hc_attn_base.weight");
            lw.hc_scale[0] = w(b + "hc_attn_scale.weight");
            lw.hc_fn[1] = w(b + "hc_ffn_fn.weight");
            lw.hc_base[1] = w(b + "hc_ffn_base.weight");
            lw.hc_scale[1] = w(b + "hc_ffn_scale.weight");
            attention_weights(lw, b);
            lw.mix_edit = tc.edit(l, "attn");
            lw.sh_edit = tc.edit(l, "shexp");
            lw.ffn_edit = tc.edit(l, "ffn");
            lw.eng_edit = tc.edit(l, "engram");
            if (is_attn(l)) {
                lw.ik = w(b + "indexer.attn_k.weight");
                lw.ik_norm = w(b + "indexer.k_norm.weight");
                lw.iv = w(b + "indexer_compressor_value.weight");
                lw.ig = w(b + "indexer_compressor_gate.weight");
                lw.ape = w(b + "indexer_compressor_ape.weight");
                lw.ip_norm = w(b + "indexer_compressor_norm.weight");
                lw.iq = w(b + "indexer.attn_q_b.weight");
                lw.iproj = w(b + "indexer.proj.weight");
            }
            if (l < NDENSE) {
                lw.gate = w(b + "ffn_gate.weight");
                lw.up = w(b + "ffn_up.weight");
                lw.down = w(b + "ffn_down.weight");
            } else {
                lw.router = w(b + "ffn_gate_inp.weight");
                lw.bias = w(b + "exp_probs_b.bias");
                lw.ldown = w(b + "ffn_routed_down.weight");
                lw.lup = w(b + "ffn_routed_up.weight");
                lw.sh_gate = w(b + "ffn_gate_shexp.weight");
                lw.sh_up = w(b + "ffn_up_shexp.weight");
                lw.sh_down = w(b + "ffn_down_shexp.weight");
            }
            if (eng[l] >= 0) {
                lw.ekv = w(b + "engram_kv.weight");
                lw.ekv_b = w(b + "engram_kv_b.weight");
                lw.egate = w(b + "engram_gate.weight");
                lw.enorm = w(b + "engram_lookup_norm.weight");
                lw.egamma = w(b + "engram_pre_gamma.weight");
                lw.ehs = w(b + "engram_hc_scale.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
            hh_fn = w("output_hc_fn.weight");
            hh_base = w("output_hc_base.weight");
            hh_scale = w("output_hc_scale.weight");
            if (g_mind.wanted()) {
                cfn.resize(NB * DR + NB + 1);
                m.get("output_hc_fn.weight").read(0, (size_t)NB * DR * 4, cfn.data());
                m.get("output_hc_base.weight").read(0, NB * 4, &cfn[NB * DR]);
                m.get("output_hc_scale.weight").read(0, 4, &cfn[NB * DR + NB]);
            }
        }

        for (int b = 0; b < NDF; b++) {
            if (!drafts(b))
                continue;
            const string p = "blk." + to_string(DFT + 4 * b) + ".dfly.";
            Layer& lw = DF[b];
            lw.attn_norm = w(p + "attn_norm.weight");
            attention_weights(lw, p);
            lw.ffn_norm = w(p + "ffn_norm.weight");
            lw.gate = w(p + "ffn_gate.weight");
            lw.up = w(p + "ffn_up.weight");
            lw.down = w(p + "ffn_down.weight");
        }
        if (has_mtp && l1 == NL) {
            dw.eh = w("dfly.fuse.eh_proj.weight");
            dw.en = w("dfly.fuse.enorm.weight");
            dw.hn = w("dfly.fuse.hnorm.weight");
            dw.g[0] = w("dfly.fuse.gate");
            dw.g[1] = w("dfly.fuse.gate1");
            dw.g[2] = w("dfly.fuse.gate2");
            dw.norm = w("dfly.output_norm.weight");
            dw.out = w("dfly.output.weight");
            dw.lgate = w("dfly.lc.gate.weight");
            dw.lup = w("dfly.lc.up.weight");
            dw.ldown = w("dfly.lc.down.weight");
            dw.lout = w("dfly.lc.out.weight");
            dw.lhn = w("dfly.lc.hidden_norm.weight");
            dw.len = w("dfly.lc.embed_norm.weight");
            dw.lscale = w("dfly.lc.slot_scale");
            dw.cw = w("dfly.conf.weight");
            dw.cb = w("dfly.conf.bias");
        }
        if (has_mtp && l1 == NL && !share) {   // the drafts' embeddings: token_embd as it is (Q8_0), the GPU reads a row a draft
            const Tensor& te = m.get("token_embd.weight");
            void* p = nullptr;
            CK(cudaHostAlloc(&p, te.size + 16, cudaHostAllocPortable | cudaHostAllocMapped));
            if (te.type != fb::T_Q8_0 || te.ne[0] != D || !te.read(0, te.size, p)) {
                fprintf(stderr, "DFly: token_embd is not a Q8_0 table of %d-wide rows\n", D);
                exit(1);
            }
            embq = (const uint8_t*)p;
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));

        float f[RD];
        for (int i = 0; i < RD / 2; i++) {
            f[i] = (float)std::pow(m.hpf(A + "rope.freq_base"), -2.0 * i / RD);
            f[RD / 2 + i] = (float)std::pow(m.hpf(A + "rope.freq_base_swa"), -2.0 * i / RD);
        }
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        CK(cudaMemcpy(rf, f, sizeof f, cudaMemcpyHostToDevice));
        CK(cudaSetDevice(d0));

        const size_t T2 = tm + 2;
        auto hp = [&](size_t n, const char* label) {
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hR = hp(T2 * DR, "staging: hR");
        for (int i = 0; i < NG; i++)
            if (elayer[i] >= l0 && elayer[i] < l1)
                he[i] = hp(T2 * NGH * ED, "staging: Engram rows");
        hxf = hp(T2 * DL, "staging: hxf");
        hyr = hp(T2 * DL, "staging: hyr");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
            htemp = hp(LMAX, "staging: sampling candidates");
            hmass = (double*)hp(LMAX * 2, "staging: sampling candidates");
            if (g_mind.wanted())
                hmind = hp(Mind::STEP * (size_t)DR, "staging: Residual view");
        }
        if (has_mtp && l1 == NL) {
            hdm = (Meta*)hp(sizeof(Meta) / 4, "staging: DFly");
            hdx = hp(LMAX * (size_t)D, "staging: DFly");
            hdconf = hp(LMAX, "staging: DFly");
            hdid = (int*)hp(LMAX * 2, "staging: DFly");
            hdrow = (int*)hp(LMAX, "staging: DFly");
        }
        hwts = hp(at() * NL, "staging: hwts");
        hids = (int*)hp(at() * NL, "staging: hids");
        hpos = (int*)hp(at() * NL, "staging: hpos");
        if (tm > PT) {
            xph = (int*)hp(xpn(), "staging: lots");
            hslot = (int*)hp(NE * NL, "staging: lots");
            if (xr_bytes && !(xrh = pinned->alloc(XRH * XRB * xr_bytes, "staging: expert stream ring", 4096))) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }
        }
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
    }

    // nothing to clear: every state row is written before it is read
    void reset(int, cudaStream_t) {}

    // ---- CUDA graphs: keys layer * 8 + job (0 attention, 1 route, 2 experts, 3 combine, 4 Engram), the head NL * 8 (6: with
    // sampling candidates)

    void clear_graphs() { graphs.clear(); }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key % 1024);
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        for (int l = l0; l < l1; l++) {
            run(l * 8, T, st, [&](cudaStream_t q) { mixer(l, T, q); });
            run(l * 8 + 1, T, st, [&](cudaStream_t q) { route(l, T, q); });
            run(l * 8 + 3, T, st, [&](cudaStream_t q) { combine(l, T, q); });
            if (!xc->L[l].ex.empty())
                run(l * 8 + 2, T, st, [&](cudaStream_t q) { moe(l, T, q); });
            if (eng[l] >= 0)
                run(l * 8 + 4, T, st, [&](cudaStream_t q) { engram(l, T, q); });
        }

        if (l1 == NL && T <= LMAX) {
            run(NL * 8, T, st, [&](cudaStream_t q) { head(T, q); });
            run(NL * 8 + 6, T, st, [&](cudaStream_t q) { head_cand(T, q); });
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T: float weights in a GEMV that splits their long rows (op_gemvf; bf16 at few rows op_gemvb) or, read
    // once, on the tensor cores (op_gemmf: about 20 us at least); quantized ones by fbcu
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (wt.type == fb::T_BF16 && M <= (wt.K < 1024 ? 8 : 4) && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (wt.type == fb::T_F32 || wt.type == fb::T_F16 || wt.type == fb::T_BF16) {
            const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
            if (wt.K < 1024 ? M > 8 : M > 16 && wt.N > 32 && wt.N * M > 12000)
                op_gemmf(wt.p, ft, X, Y, M, wt.N, wt.K, 1, st);
            else
                op_gemvf(wt.p, ft, X, Y, M, wt.N, wt.K, st, 1024);
            return;
        }

        const auto fl = [](int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; };
        if (!prev || fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type))
            cu_quant(wt.type, X, M, wt.K, act);   // every K is a multiple of 256
        // the GEMV reads the weights once for every 8 rows: more on the tensor cores, up to 32 in 32-row tiles
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    static const float* fp(const Wt& t) { return (const float*)t.p; }

    // layer l's attention between its hyper-connection read and write
    // (r0: the step's row of the first token, of a pass of a longer step)
    void mixer(int l, int T, cudaStream_t st, int r0 = 0) {
        Layer& lw = L[l];
        float* R = this->R + (size_t)r0 * DR;
        gemm(lw.hc_fn[0], R, raw, T, st);
        hy_hc_in(raw, R, fp(lw.hc_scale[0]), fp(lw.hc_base[0]), fp(lw.attn_norm), eps, heps, mag, true, mixa, x, T, st);
        attention(l, T, st, r0);
        hy_hc_post(R, y, nullptr, mixa, fp(lw.attn_post), eps, T, st);
    }

    void* pages(int l) const { return (uint8_t*)kvp + (size_t)(attn_before(l) - attn_before(l0)) * npage * HY_PAGE * kv_bytes(kvt); }

    // x's q (absorbed) and rows of latent and rotary key, at m's positions
    void attention_in(Layer& lw, int H, const float* fr, int T, const Meta* m, cudaStream_t st, int r0 = 0) {
        gemm(lw.q_a, x, qr, T, st);
        op_rms(qr, QR, qr, QR, fp(lw.q_norm), 1, T, QR, eps, st);
        gemm(lw.q_b, qr, q, T, st);
        hy_rope(q, T, H, QH, (size_t)H * QH, fr, m, st, r0);
        hy_headmm(lw.kb.p, q, QH, qa, AK, H, AD, QN, T, st);
        hy_q_rot(q, qa, H, T, st);
        gemm(lw.kv, x, lat, T, st);
        op_rms(lat, AK, lat, AK, fp(lw.kv_norm), 1, T, AD, eps, st);
        hy_rope(lat, T, 1, AK, AK, fr, m, st, r0);
    }

    // the heads' values, gated and projected, into y
    void attention_out(Layer& lw, int H, int T, cudaStream_t st) {
        hy_headmm(lw.vb.p, o, AD, ov, VH, H, VH, AD, T, st);
        gemm(lw.og, x, og, T, st);
        hy_gate(ov, og, (size_t)T * H * VH, st);
        gemm(lw.wo, ov, y, T, st);
    }

    void attention(int l, int T, cudaStream_t st, int r0) {
        Layer& lw = L[l];
        const bool sparse = is_attn(l);
        const int H = heads(l);
        const float* fr = rf + (sparse ? 0 : RD / 2);
        void* rg = ring_of(l);
        attention_in(lw, H, fr, T, md, st, r0);

        if (sparse) {
            void* pg = pages(l);
            int* rp = rpr + (size_t)(attn_before(l) - attn_before(l0)) * nslot * HY_RING * 3;
            hy_kv_put(lat, pg, kvt, T, md, st, r0);
            gemm(lw.ik, x, ikb, T, st);
            op_rms(ikb, ID, ikb, ID, fp(lw.ik_norm), 1, T, ID, eps, st);
            gemm(lw.iv, ikb, ivb, T, st);
            gemm(lw.ig, ikb, igb, T, st);
            hy_ring_put(ivb, ID, rg, sR, kvt, T, md, st, r0);
            hy_ring_put(igb, ID, (uint8_t*)rg + (size_t)HY_RING * ID * kv_bytes(kvt), sR, kvt, T, md, st, r0);
            hy_pos_put(rp, T, md, st, r0);
            hy_pool(rg, sR, rp, fp(lw.ape), fp(lw.ip_norm), eps, fr, pg, kvt, T, md, st, r0);

            // the indexer's picks of the queries past 511 pools
            gemm(lw.iq, qr, iq, T, st);
            hy_rope(iq, T, IH, ID, IH * ID, fr, md, st, r0);
            gemm(lw.iproj, x, iw, T, st);
            const int cap = CTX / POOL, b = (l - DFT) / 4;
            int* sl = l >= DFT && drafts(b) ? dsel[b] + (size_t)r0 * ITOP : sel;   // (kept for the drafter)
            for (int t0 = 0; t0 < T; t0 += QC) {
                const int nq = std::min(QC, T - t0);
                hy_idx_score(iq, iw, pg, kvt, isc, cap, t0, nq, md, st, r0);
                hy_idx_top(isc, cap, sl, t0, nq, md, st, r0);
            }

            hy_attn(qa, H, nullptr, 0, pg, sl, kvt, fp(lw.sinks), o, part, T, md, st, nullptr, r0);
        } else {
            hy_ring_put(lat, AK, rg, sR, kvt, T, md, st, r0);
            hy_attn(qa, H, rg, sR, nullptr, nullptr, kvt, fp(lw.sinks), o, part, T, md, st, nullptr, r0);
        }

        attention_out(lw, H, T, st);
        op_edit(y, D, lw.mix_edit, T, D, st);
    }

    void engram(int l, int T, cudaStream_t st, int r0 = 0) {
        Layer& lw = L[l];
        float *er = e[eng[l]] + (size_t)r0 * NGH * ED, *R = this->R + (size_t)r0 * DR;
        hy_engram_rows(er, fp(lw.enorm), eeps, T, st);
        gemm(lw.ekv, er, ekvb, T, st);
        op_edit(ekvb + NB * D, (NB + 1) * D, lw.eng_edit, T, D, st);
        hy_engram(R, er, ekvb, fp(lw.ekv_b), fp(lw.egate), fp(lw.egamma), fp(lw.ehs), eeps, T, st);
    }

    // layer l's FFN up to the experts: its coefficients, its input, routing, the latent and the shared expert (layer 0: its FFN)
    void route(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        gemm(lw.hc_fn[1], R, raw, T, st);
        hy_hc_in(raw, R, fp(lw.hc_scale[1]), fp(lw.hc_base[1]), fp(lw.ffn_norm), eps, heps, mag, true, mixf, xf, T, st);
        if (l < NDENSE) {
            gemm(lw.gate, xf, hg, T, st);
            gemm(lw.up, xf, hu, T, st, &lw.gate);
            hy_swiglu(hg, hu, (size_t)T * DFF, st);
            gemm(lw.down, hg, ys, T, st);
            op_edit(ys, D, lw.sh_edit, T, D, st);
            return;
        }

        gemm(lw.router, xf, lg, T, st);
        hy_route(lg, fp(lw.bias), rscale, T, ids, wts, xc->L[l].dslot, ng, gslot, goff, rows, pos, nmiss, st);
        gemm(lw.ldown, xf, zl, T, st);
        gemm(lw.sh_gate, xf, hg, T, st, &lw.ldown);
        gemm(lw.sh_up, xf, hu, T, st, &lw.sh_gate);
        hy_swiglu(hg, hu, (size_t)T * FF, st);
        gemm(lw.sh_down, hg, ys, T, st);
        op_edit(ys, D, lw.sh_edit, T, D, st);
    }

    void moe(int l, int T, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const uint8_t* wd = xl.slab + 2 * FF * xl.ldg;
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        cu_quant(xl.tg, zl, T, DL, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma) {
            cu_mma_tiles(xl.tg, DL, ng, goff, gmax, tiles);
            cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, 2 * FF, DL);
        } else {
            cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, DL);
        }
        hy_swiglu_rows(gu, hh, A, clamp, st);
        cu_quant(xl.td, hh, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
        if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
        if (mma)
            cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, DL, FF);
        else
            cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, DL, FF);
    }

    // ---- a long step's

    template <class F> static void passes(int T, F f) {
        for (int r0 = 0; r0 < T; r0 += PT)
            f(r0, std::min(PT, T - r0));
    }

    // a layer's FFN inputs (into ys), routing and latent
    void route_long(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        const bool dense = l < NDENSE;
        if (!dense) {
            CK(cudaMemsetAsync(zs, 0, (size_t)T * DL * 4, st));
            CK(cudaMemcpyAsync(rslot, xc->L[l].dslot, NE * 4, cudaMemcpyDeviceToDevice, st));
        }
        passes(T, [&](int r0, int n) {
            const float* r = R + (size_t)r0 * DR;
            float* in = ys + (size_t)r0 * D;
            gemm(lw.hc_fn[1], r, raw, n, st);
            hy_hc_in(raw, r, fp(lw.hc_scale[1]), fp(lw.hc_base[1]), fp(lw.ffn_norm), eps, heps, mag, true, mixf + (size_t)r0 * MIX, in, n, st);
            if (dense)
                return;
            gemm(lw.router, in, lg, n, st);
            hy_topk(lg, fp(lw.bias), rscale, n, ids + (size_t)r0 * TOPK, wts + (size_t)r0 * TOPK, st);
            gemm(lw.ldown, in, zl + (size_t)r0 * DL, n, st);
        });
        if (!dense)
            cu_quant(xc->L[l].tg, zl, T, DL, xq, CU_GROUPED);
    }

    // the shared expert (layer 0: its FFN) of the inputs in ys, in place
    void shared_long(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        const bool dense = l < NDENSE;
        const Wt &g = dense ? lw.gate : lw.sh_gate, &u = dense ? lw.up : lw.sh_up, &d = dense ? lw.down : lw.sh_down;
        passes(T, [&](int r0, int n) {
            float* v = ys + (size_t)r0 * D;
            gemm(g, v, hg, n, st);
            gemm(u, v, hu, n, st, &g);
            hy_swiglu(hg, hu, (size_t)n * (dense ? DFF : FF), st);
            gemm(d, hg, v, n, st);
            op_edit(v, D, lw.sh_edit, n, D, st);
        });
    }

    // one lot of layer l's experts, in slab's slots of sb bytes, added to zs
    void moe_lot(int l, const Lot& q, const uint8_t* slab, size_t sb, cudaStream_t st) {
        const XCache::Layer& xl = xc->L[l];
        const uint8_t* wd = slab + 2 * FF * xl.ldg;
        const int *n = xpd + q.at, *slot = n + 1, *off = slot + q.nb, *row = off + q.nb + 1, *ent = row + q.nr, *tok = ent + 2 * q.nr;
        cu_mma_tiles(xl.tg, DL, n, off, q.nb, tiles);
        cu_mma_grouped(xl.tg, slab, xl.ldg, sb, tiles, slot, off, row, q.nb, q.nr, xq, gu, 2 * FF, DL);
        hy_swiglu_rows(gu, hh, q.nr, clamp, st);
        cu_quant(xl.td, hh, q.nr, FF, act, CU_GROUPED);
        if (cu_fp4(xl.td, FF) != cu_fp4(xl.tg, DL))
            cu_mma_tiles(xl.td, FF, n, off, q.nb, tiles);
        cu_mma_grouped(xl.td, wd, xl.ldd, sb, tiles, slot, off, nullptr, q.nb, q.nr, act, yd, DL, FF);
        hy_lot_sum(yd, tok, tok + q.nr, ent, wts, zs, q.nu, st);
    }

    // more: the latent sums of the experts that ran elsewhere, in host memory
    void combine_long(int l, int T, const vector<const float*>& more, cudaStream_t st) {
        Layer& lw = L[l];
        for (const float* z : more)
            op_add(zs, z, (size_t)T * DL, st);
        passes(T, [&](int r0, int n) {
            float *r = R + (size_t)r0 * DR, *v = ys + (size_t)r0 * D;
            const float* mx = mixf + (size_t)r0 * MIX;
            if (l < NDENSE) {
                hy_hc_post(r, v, nullptr, mx, fp(lw.ffn_post), eps, n, st);
                return;
            }
            gemm(lw.lup, zs + (size_t)r0 * DL, yl, n, st);
            op_edit(yl, D, lw.ffn_edit, n, D, st);
            hy_hc_post(r, yl, v, mx, fp(lw.ffn_post), eps, n, st);
        });
    }

    // a long step's lots of layer l from its routing (hids, hslot), into xph; with a ring the misses of at least xr_rows rows
    // stream (0: those the CPU, which takes the ones of the fewest rows, would not get done by the time the others have)
    // (own: the layer's stage)
    void plan_long(int l, int T, int xr_rows, Long& g, int own) {
        const int *rid = hids + l * at(), *rs = hslot + l * NE;
        const int A = T * TOPK, am = (int)a2();
        int cnt[NE] = {};
        for (int i = 0; i < A; i++)
            cnt[rid[i]]++;

        struct Piece {   // of an expert's rows: n from row r of a lot
            int lot, r, n;
        };
        struct Fill {
            int *row, *ent, *tok, *start;
            int ne = 0, nu = 0;
        };
        vector<Piece> ps[NE];
        vector<Lot> lots;
        auto pack = [&](const vector<pair<int, int>>& es) {   // (expert, slot) into lots of up to am rows
            const int first = (int)lots.size();
            vector<vector<std::array<int, 2>>> gr;            // a lot's (slot, rows)
            for (auto [e, slot] : es)
                for (int left = cnt[e]; left;) {
                    if ((int)lots.size() == first || lots.back().nr == am) {
                        lots.push_back({});
                        gr.push_back({});
                    }
                    Lot& q = lots.back();
                    const int n = std::min(left, am - q.nr);
                    ps[e].push_back({ (int)lots.size() - 1, q.nr, n });
                    gr.back().push_back({ slot, n });
                    q.nr += n;
                    left -= n;
                }
            for (size_t k = first; k < lots.size(); k++) {
                Lot& q = lots[k];
                auto& y = gr[k - first];
                q.nb = (int)y.size();
                q.at = g.n;
                int* p = xph + q.at;
                *p++ = q.nb;
                for (auto& x : y)
                    *p++ = x[0];
                int o = 0;
                for (auto& x : y) {
                    *p++ = o;
                    o += x[1];
                }
                *p = o;
                g.n += 2 * q.nb + 2 + 5 * q.nr + 1;
            }
            return first;
        };

        vector<pair<int, int>> es;
        for (int e = 0; e < NE; e++)
            if (cnt[e] && rs[e] >= 0)
                es.push_back({ e, rs[e] });
        pack(es);
        const size_t nres = lots.size();
        vector<int> at_part, miss;
        bool pin[NE] = {};
        for (const Part& p : g.parts)
            for (int e : p.e)
                g.streamed[e] = rs[e] < 0;
        for (int e = 0; e < NE; e++)
            if (cnt[e] && rs[e] < 0 && !g.streamed[e])
                miss.push_back(e);
        if (xrd) {
            const float cx = cost_x[g_dev()].load(), cr = cost_r.load();
            const double x = (cx ? cx : xr_bytes / 12.0) / g.last.size(), r = cr ? cr : xr_bytes / 80.0;
            for (int e : miss)
                pin[e] = xc->pinned(l, e);
            auto worth = [&](int e) { return pin[e] ? 2 * cnt[e] : cnt[e]; };   // (one to be copied first starves the link)
            std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) { return worth(a) < worth(b); });
            double cpu = 0;
            size_t k = 0;
            if (!xr_rows)
                while (k < miss.size() && (cpu += r * (cnt[miss[k]] + 2)) <= x * (miss.size() - k - 1))
                    k++;
            for (; k < miss.size(); k++)
                g.streamed[miss[k]] = cnt[miss[k]] >= xr_rows;
        }
        for (int e : miss)
            g.streamed[e] ? g.nx++ : g.nr += cnt[e] + 2;
        std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) { return pin[a] > pin[b]; });
        for (int e : miss) {
            if (!g.streamed[e])
                continue;
            if ((int)g.parts.size() == g.ahead || (int)g.parts.back().e.size() == XRB)
                add_part(g, own);
            g.parts.back().e.push_back(e);
        }
        for (Part& p : g.parts) {
            es.clear();
            for (int k = 0; k < (int)p.e.size(); k++)
                if (cnt[p.e[k]] && rs[p.e[k]] < 0)
                    es.push_back({ p.e[k], k });
            at_part.push_back(pack(es));
        }

        vector<Fill> f(lots.size());
        for (size_t k = 0; k < lots.size(); k++) {
            const Lot& q = lots[k];
            f[k].row = xph + q.at + 2 * q.nb + 2;
            f[k].ent = f[k].row + q.nr;
            f[k].tok = f[k].ent + 2 * q.nr;
            f[k].start = f[k].tok + q.nr;
        }
        int cur[NE] = {}, used[NE] = {};
        for (int i = 0; i < A; i++) {
            const int e = rid[i], t = i / TOPK;
            if (ps[e].empty())
                continue;
            if (used[e] == ps[e][cur[e]].n) {
                cur[e]++;
                used[e] = 0;
            }
            const Piece& x = ps[e][cur[e]];
            Fill& y = f[x.lot];
            const int r = x.r + used[e]++;
            y.row[r] = t;
            if (!y.nu || y.tok[y.nu - 1] != t) {
                y.start[y.nu] = y.ne;
                y.tok[y.nu++] = t;
            }
            y.ent[2 * y.ne] = i;
            y.ent[2 * y.ne++ + 1] = r;
        }
        for (size_t k = 0; k < lots.size(); k++) {
            f[k].start[f[k].nu] = f[k].ne;
            lots[k].nu = f[k].nu;
        }

        g.res.assign(lots.begin(), lots.begin() + nres);
        for (size_t p = 0; p < g.parts.size(); p++)
            g.parts[p].lots.assign(lots.begin() + at_part[p], p + 1 < g.parts.size() ? lots.begin() + at_part[p + 1] : lots.end());
    }

    // another part of g, on the stage with the fewest (another than the layer's: as if it had two more, for its copies)
    static void add_part(Long& g, int own) {
        int at = own, best = 1 << 30;
        for (int k = 0; k < (int)g.last.size(); k++) {
            const int n = (int)std::count_if(g.parts.begin(), g.parts.end(), [&](const Part& p) { return p.on == k; }) + 2 * (k != own);
            if (n < best)
                best = n, at = k;
        }
        g.parts.push_back({});
        g.parts.back().on = at;
    }

    // the misses layer l's step of T tokens will most likely route to, as the rings' parts: by their scores, those due 8 rows
    void look_ahead(int l, int T, Long& g, int own) {
        const auto& y = xc->L[l];
        vector<pair<double, int>> v;
        double sum = 0;
        for (int e = 0; e < NE; e++)
            sum += xc->score(l, e);
        for (int e = 0; e < NE; e++)
            if (const double x = xc->score(l, e); y.slot[e] < 0 && x * T * TOPK >= 8 * sum)
                v.push_back({ -x, e });
        const int n = std::min<int>((int)v.size() / XRB, XRH * (int)g.last.size() - 2 * ((int)g.last.size() - 1));
        std::partial_sort(v.begin(), v.begin() + n * XRB, v.end());
        for (int k = 0; k < n * XRB; k++) {
            if (k % XRB == 0)
                add_part(g, own);
            g.parts.back().e.push_back(v[k].second);
        }
        g.ahead = n;
    }

    void combine(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        if (l < NDENSE) {
            hy_hc_post(R, ys, nullptr, mixf, fp(lw.ffn_post), eps, T, st);
        } else {
            hy_moe_sum(!xc->L[l].ex.empty() ? yd : nullptr, pos, wts, hyr, nmiss, zs, T, st);
            gemm(lw.lup, zs, yl, T, st);
            op_edit(yl, D, lw.ffn_edit, T, D, st);
            hy_hc_post(R, yl, ys, mixf, fp(lw.ffn_post), eps, T, st);
        }
        // FB_HY_DUMP=<prefix> (with --graphs 0): the residual after layer l of this stage's n-th step into <prefix>.<n>.<l>.f32
        static const char* dump = getenv("FB_HY_DUMP");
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

    // ---- the DFly drafter: n rows, DS a segment

    // the segments' first rows fused with the model's last hidden states of their source rows (the head's xh)
    void draft_fuse(int n, cudaStream_t st) {
        const int nd = n / DS;
        hy_fuse_in(dx, xh, drow, fp(dw.en), fp(dw.hn), eps, x, nd, st);
        gemm(dw.eh, x, y, nd, st);
        hy_fuse_add(dx, y, fp(dw.g[0]), fp(dw.g[1]), fp(dw.g[2]), nd, st);
    }

    void draft_block(int b, int n, cudaStream_t st) {
        Layer& lw = DF[b];
        op_rms(dx, D, x, D, fp(lw.attn_norm), 1, n, D, eps, st);
        attention_in(lw, AHS, rf, n, dmd, st);
        hy_attn(qa, AHS, nullptr, 0, pages(DFT + 4 * b), dsel[b], kvt, fp(lw.sinks), o, part, n, dmd, st, lat);
        attention_out(lw, AHS, n, st);
        hy_add(dx, y, fp(lw.attn_post), eps, n, st);
        op_rms(dx, D, x, D, fp(lw.ffn_norm), 1, n, D, eps, st);
        gemm(lw.gate, x, hg, n, st);
        gemm(lw.up, x, hu, n, st, &lw.gate);
        hy_swiglu(hg, hu, (size_t)n * DFDF, st);
        gemm(lw.down, hg, y, n, st);
        hy_add(dx, y, nullptr, eps, n, st);
    }

    // the drafts one after another: the head's logits, corrected by each row's hidden state and the token before it
    void draft_head(int n, cudaStream_t st) {
        const int nd = n / DS;
        op_rms(dx, D, xh, D, fp(dw.norm), 1, n, D, eps, st);
        gemm(dw.out, xh, logits, n, st);
        for (int k = 0; k < DS; k++) {
            hy_lc_in(xh, embq, did, k, fp(dw.lhn), fp(dw.len), eps, x, nd, st);
            gemm(dw.lgate, x, hg, nd, st);
            gemm(dw.lup, x, hu, nd, st, &dw.lgate);
            hy_swiglu(hg, hu, (size_t)nd * D, st);
            gemm(dw.ldown, hg, dlow, nd, st);
            hy_scale(dlow, fp(dw.lscale) + k, nd * DLR, st);
            gemm(dw.lout, dlow, ddelta, nd, st);
            hy_lc_pick(logits, ddelta, NV, xh, dlow, fp(dw.cw), fp(dw.cb), k, did, dconf, nd, st);
        }
    }

    // the draft rows of the segments ds (each sampled; on the CPU, after sampling) at positions s + 1 .. s + DS after a
    // segment's last kept token s, into hdm, hdx and hdid
    void draft_plan(vector<Seg>& sg, const vector<int>& ds, const Meta& M) {
        const Tensor& te = tc.model.get("token_embd.weight");
        Meta& m = *hdm;
        meta_init(m);
        int t = 0;
        for (int g = 0; g < (int)ds.size(); g++) {
            const Seg& sq = sg[ds[g]];
            const int kept = sq.draft >= 0 ? sq.acc : (int)sq.tok.size(), first = (int)sq.tok.size() - sq.nlog;
            const int s = sq.p0 + kept - 1, next = sq.draft >= 0 ? sq.outs.back() : sq.out;
            m.s0[g] = M.s0[ds[g]] + kept - 1;
            m.sn[g] = DS;
            m.sslot[g] = sq.sq->slot;
            m.poff[g] = m.npages;
            std::copy(sq.sq->pages.begin(), sq.sq->pages.end(), m.page + m.npages);
            m.npages += (int)sq.sq->pages.size();
            hdrow[g] = sq.lrow0 + kept - 1 - first;
            hdid[g * (DS + 1)] = next;
            for (int i = 0; i < DS; i++, t++) {
                m.pos[t] = s + 1 + i;
                sq.sq->rope(s + 1 + i, m.rp[t]);
                m.slot[t] = sq.sq->slot;
                m.tseg[t] = g;
                deq(te.type, te.row(i ? DMASK : next), D, hdx + (size_t)t * D);
            }
        }

        m.T = t;
        m.nseg = (int)ds.size();
    }

    // n rows of the residual r as the head reads them before its norm, sum_c pre_c R_c, into x (Residual view)
    void mix(const float* r, float* x, int n) const {
        const float *base = &cfn[NB * DR], sc = cfn[NB * DR + NB];
        for (int t = 0; t < n; t++, r += DR, x += D) {
            double ss = 0;
            for (int i = 0; i < DR; i++)
                ss += r[i] * r[i];
            const float rs = 1.f / std::sqrt((float)(ss / DR) + eps);
            float p[NB];
            for (int c = 0; c < NB; c++) {
                double a = 0;
                for (int i = 0; i < DR; i++)
                    a += cfn[(size_t)c * DR + i] * r[i];
                p[c] = 1.f / (1.f + std::exp(-((float)a * rs * sc + base[c]))) + heps;
            }

            for (int i = 0; i < D; i++)
                x[i] = p[0] * r[i] + p[1] * r[D + i] + p[2] * r[2 * D + i] + p[3] * r[3 * D + i];
        }
    }

    void head(int nlog, cudaStream_t st) {
        op_gather_rows(R, DR, nlog, Rg, md, st);
        gemm(hh_fn, Rg, raw, nlog, st);
        hy_hc_in(raw, Rg, fp(hh_scale), fp(hh_base), fp(out_norm), eps, heps, 0, false, nullptr, xh, nlog, st);
        gemm(out, xh, logits, nlog, st);
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
        hy_mass(logits, nlog, NV, temp, zpart, mass, st);
    }

    // as qfn::Model::sample_cand; without top_k from the row's mass too, reading the row only for a draw its candidates miss
    int sample_cand(int r, const Sampling& sp, std::mt19937& rng) {
        const int n = hccnt[r];
        thread_local vector<float> row(NV);
        auto read = [&] {
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(row.data(), logits + (size_t)r * NV, (size_t)NV * 4, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(d0));
            return row.data();
        };
        if (n < 1 || n > CCAP)
            return sample(read(), sp, rng);

        const float* v = hcval + (size_t)r * CCAP;
        const int* t = hcidx + (size_t)r * CCAP;
        thread_local vector<int> o;
        o.resize(n);
        for (int i = 0; i < n; i++)
            o[i] = i;
        const bool all = sp.temp > 0 && sp.top_k < 1;
        int k = sp.temp <= 0 ? 1 : all ? n : std::min(sp.top_k, n);
        std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && t[a] < t[b]); });
        if (sp.temp <= 0)
            return t[o[0]];

        vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += p[i] = std::exp((v[o[i]] - v[o[0]]) / sp.temp);
        const bool whole = !all || n == NV || p[k - 1] < sp.min_p;   // the candidates hold every token that may be drawn
        if (!whole && sp.min_p > 0)
            return sample(read(), sp, rng);

        if (!whole) {
            sum = hmass[r];
            if (sp.top_p >= 1) {
                double u = std::generate_canonical<double, 53>(rng) * sum;
                for (int i = 0; i < n; i++)
                    if ((u -= p[i]) <= 0)
                        return t[o[i]];

                const float *lo = read(), low = v[o[n - 1]];   // among the others, in any order
                int last = t[o[n - 1]];
                for (int i = 0; i < NV; i++)
                    if (lo[i] < low && lo[i] > -INFINITY) {
                        last = i;
                        if ((u -= std::exp((lo[i] - v[o[0]]) / sp.temp)) <= 0)
                            break;
                    }
                return last;
            }

            double in = 0;
            for (double x : p)
                in += x;
            if (in < sp.top_p * sum)
                return sample(read(), sp, rng);
        }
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

    // as qfn::Model::sample, over this vocabulary
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k <= 256) {
            k = g_glue.topk(lo, NV, k, idx.data());
        } else {
            const int c = g_glue.above(lo, NV, -INFINITY, idx.data(), NV);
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

    // the step's token rows t0 .. t1 - 1 into hR (every copy)
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            float* r = hR + (size_t)i * DR;
            if (img[i])
                memcpy(r, img[i], D * 4);
            else
                deq(t.type, t.row(tok[i]), D, r);
            for (int c = 1; c < NB; c++)
                memcpy(r + c * D, r, D * 4);
        }
    }

    // Engram module ei's rows of a segment's tokens t0 .. t1 - 1 into he[ei] rows row0 + t, through the row cache (the misses
    // read together). The token's compressed id and the 2 before it hash the 2- and 3-grams ending there, 8 heads each; a
    // position before the start counts as padding, an image's as its placeholder token; image tokens get no rows
    void ngram_rows(const Seg& sg, int row0, int t0, int t1, int ei) {
        const Tensor& tab = tc.model.get("per_layer_token_embd.weight");
        const int p0 = sg.p0;
        const size_t rb = tab.nb1();
        auto id = [&](int p) {
            const int t = p < 0 ? -1 : p < p0 ? sg.prev[p0 - 1 - p] : sg.tok[p - p0];
            return (uint64_t)(t < 0 || t >= (int)tmap.size() ? epad : tmap[t]);
        };

        thread_local vector<uint8_t> buf;
        thread_local vector<uint64_t> idx;
        thread_local vector<fio::Req> miss;
        const size_t n = (size_t)(t1 - t0) * NGH;
        buf.resize(n * rb);
        idx.assign(n, UINT64_MAX);   // (an image token's)
        miss.clear();
        for (int t = t0; t < t1; t++) {
            const int p = p0 + t;
            if (sg.sq->erow(p))
                continue;

            uint64_t roll = id(p) * emult[ei][0];
            for (int c = 0; c < NGH; c++) {
                if (c % 8 == 0)
                    roll ^= id(p - 1 - c / 8) * emult[ei][1 + c / 8];
                const size_t k = (size_t)(t - t0) * NGH + c;
                idx[k] = eoff[ei][c] + roll % evs[ei][c];
                if (!tc.ngram.get(idx[k], &buf[k * rb]))
                    miss.push_back({ tab.f.get(), tab.pos((size_t)idx[k] * rb), rb, &buf[k * rb] });
            }
        }

        if (!miss.empty() && !fio::read_batch(miss.data(), (int)miss.size())) {
            fprintf(stderr, "cannot read %s\n", tab.path.c_str());
            exit(1);
        }

        for (auto& r : miss)
            tc.ngram.put(idx[((uint8_t*)r.dst - buf.data()) / rb], (const uint8_t*)r.dst);
        float* er = he[ei] + (size_t)(row0 + t0) * NGH * ED;
        for (size_t k = 0; k < n; k++) {
            if (idx[k] == UINT64_MAX)
                memset(er + k * ED, 0, ED * 4);
            else
                deq(tab.type, &buf[k * rb], ED, er + k * ED);
        }
    }

    // the CPU experts, as qfn::Model's
    using Scratch = qfn::Model::Scratch;

    struct Moe {
        vector<vector<pair<int, float>>> rows;
        vector<int> used, u0, ord;
        vector<float*> xe, h, out;
        Scratch buf;
        int C = 1;
        vector<fio::BlobLru::Blob> w;
        vector<vector<int>> reads;   // per CPU domain: the experts its DRAM cache misses
        vector<vector<int>> hits;    // and those it holds
        vector<Job*> after;          // a missed expert's gate / up, released by its read
        std::once_flag once;
        vector<Job*> down;
        atomic<int> columns[RC]{};
    };

    const uint8_t* bundle(Moe& mo, int l, int ui) {
        if (xc->full)
            return xc->preloaded(l, mo.used[ui]);
        return mo.w[ui]->data();
    }

    // layer l's routing of T tokens (from the GPU): the misses' rows by expert
    // (g: a long step's, without those it streams)
    void routing(Moe& mo, int l, int T, int workers, bool tail, const Long* g = nullptr) {
        const int* rid = hids + l * at();
        const int *rpos = hpos + l * at(), *rs = hslot + l * NE;
        const float* rwts = hwts + l * at();
        mo.rows.resize(NE);
        int hit = 0;
        for (int i = 0; i < T * TOPK; i++) {
            xc->cnt[l * NE + rid[i]].fetch_add(1, std::memory_order_relaxed);
            if (g ? rs[rid[i]] >= 0 : rpos[i] >= 0)
                hit++;
            else if (!g || !g->streamed[rid[i]])
                mo.rows[rid[i]].push_back({ i / TOPK, rwts[i] });
        }

        xc->n_hit += hit;
        xc->n_all += T * TOPK;
        xc->recent(l, rid, T * TOPK, T);
        if (tail && xc->skip_tail(mo.rows, rid, rpos, rwts, T, TOPK))
            memset(hyr, 0, (size_t)T * DL * 4);

        const int nd = (int)xc->dram.size();
        for (int d = 0; d < nd; d++) {
            mo.u0.push_back((int)mo.used.size());
            for (int i = d; i < NE; i += nd)
                if (!mo.rows[i].empty())
                    mo.used.push_back(i);
        }

        mo.u0.push_back((int)mo.used.size());
        for (int d = 0; d < nd; d++)
            std::stable_sort(mo.used.begin() + mo.u0[d], mo.used.begin() + mo.u0[d + 1],
                             [&](int a, int b) { return mo.rows[a].size() > mo.rows[b].size(); });
        const int n = (int)mo.used.size();
        for (int k = 0; k < n; k++)
            mo.ord.push_back(k);
        std::sort(mo.ord.begin(), mo.ord.end(), [&](int i, int j) { return mo.used[i] < mo.used[j]; });

        // few misses: each expert's rows in chunks over the workers, up to 16 (whole panels of 64 columns each)
        mo.C = std::clamp(workers / std::max(n, 1), 1, 16);

        mo.xe.resize(n);
        mo.h.resize(n);
        mo.out.resize(n);
        mo.w.resize(n);
        size_t Rn = 0;
        for (int e : mo.used)
            Rn += mo.rows[e].size();
        float* f = Rn ? mo.buf.get(Rn * (2 * DL + FF)) : nullptr;
        for (int ui = 0; ui < n; ui++) {
            const auto& r = mo.rows[mo.used[ui]];
            mo.xe[ui] = f;
            mo.h[ui] = f += r.size() * DL;
            mo.out[ui] = f += r.size() * FF;
            f += r.size() * DL;
            for (size_t i = 0; i < r.size(); i++)
                memcpy(mo.xe[ui] + i * DL, hxf + (size_t)r[i].first * DL, DL * 4);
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

    void expert_gu(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(FF, mo.C, item % mo.C), n = span(FF, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        vector<float> gate((size_t)M * n), up((size_t)M * n);
        cpu_gemm(xl.tg, b + r0 * xl.ldg, xl.ldg, mo.xe[ui], M, DL, gate.data(), n);
        cpu_gemm(xl.tg, b + (FF + r0) * xl.ldg, xl.ldg, mo.xe[ui], M, DL, up.data(), n);
        for (int i = 0; i < M; i++) {
            float* h = mo.h[ui] + (size_t)i * FF + r0;
            const float *gr = gate.data() + (size_t)i * n, *ur = up.data() + (size_t)i * n;
            for (int k = 0; k < n; k++) {
                const float gv = std::min(gr[k], clamp), uv = std::clamp(ur[k], -clamp, clamp);
                h[k] = qfn::silu(gv) * uv;
            }
        }
    }

    void expert_down(int l, Moe& mo, int item) {
        const auto& xl = xc->L[l];
        const int ui = item / mo.C;
        const int r0 = span(DL, mo.C, item % mo.C), n = span(DL, mo.C, item % mo.C + 1) - r0;
        const int M = (int)mo.rows[mo.used[ui]].size();
        const uint8_t* b = bundle(mo, l, ui);
        vector<float> o((size_t)M * n);
        cpu_gemm(xl.td, b + 2 * FF * xl.ldg + r0 * xl.ldd, xl.ldd, mo.h[ui], M, FF, o.data(), n);
        for (int i = 0; i < M; i++)
            memcpy(mo.out[ui] + (size_t)i * DL + r0, o.data() + (size_t)i * n, n * 4);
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

    // ---- snapshots (rt/kvstore.h), in layer order so they restore under any split: a slot's window rings, pool inputs and
    // rotary positions; a page's rows of each sparse layer, whole

    template <class Stages> static size_t snap_state(Stages& st0, int slot, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t kb = kv_bytes(st0[0]->kvt), rp = (size_t)HY_RING * 3 * 4;
        const size_t oS = NWIN * RW * kb, oP = oS + NATT * RS * kb;
        for (auto* m : st0) {
            if (!ps)
                continue;
            const int dev = m->g->device, a0 = attn_before(m->l0);
            uint8_t* r = (uint8_t*)m->ring + slot * m->sR * kb;
            const size_t nw = m->nwin() * RW * kb;
            if (nw)
                ps->push_back({ dev, r, nw, h + (m->l0 - a0) * RW * kb });
            if (m->natt())
                ps->push_back({ dev, r + nw, m->natt() * RS * kb, h + oS + a0 * RS * kb });
            for (int i = 0; i < m->natt(); i++)
                ps->push_back({ dev, (uint8_t*)(m->rpr + ((size_t)i * m->nslot + slot) * HY_RING * 3), rp, h + oP + (a0 + i) * rp });
        }

        return oP + NATT * rp;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t n = HY_PAGE * kv_bytes(st0[0]->kvt);
        for (auto* m : st0)
            if (ps)
                for (int i = 0; i < m->natt(); i++)
                    ps->push_back({ m->g->device, (uint8_t*)m->kvp + ((size_t)i * m->npage + page) * n, n,
                                    h + (attn_before(m->l0) + i) * n });
        return NATT * n;
    }
};

// one wave: the stages in layer order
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

    // the CPU experts of layer l, as dsf::Pipe::cpu_experts
    Job* cpu_experts(Step* s, Model* m, const shared_ptr<Model::Moe>& mo, int l, int T, Job* ready, function<void()> route) {
        XCache* xc = m->xc;
        Job* sum = add_job(s, m->cpu, K_COMBINE, l);
        sum->prep = [mo](Job& j) {
            mo->w.clear();
            j.items = mo->used.empty() || mo->C > 1 ? 0 : Model::RC;
        };

        sum->cpu = [m, mo, T](Job&, int i) { m->reduce(*mo, T, i); };
        auto gate_up = [m, mo, l](int item) {   // chunk item % C of expert item / C (C 1: its down rows too)
            m->expert_gu(l, *mo, item);
            if (mo->C == 1)
                m->expert_down(l, *mo, item);
            else
                release(mo->down[item / mo->C]);
        };

        // per CPU domain: the experts in its DRAM cache start at once (gu, released by rd's prep), each missed one when
        // its read is done, so the reads overlap the CPU's work
        for (int d = 0; d < (int)xc->lane.size(); d++) {
            Job* gu = add_job(s, xc->lane[d], K_EXPERTS, l);
            gu->wait = 1;
            gu->deps.push_back(ready);   // (for the hop statistics)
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
                for (int ui = mo->u0[d]; ui < mo->u0[d + 1]; ui++) {
                    if (!xc->full) {
                        auto& cache = *xc->dram[d];
                        mo->w[ui] = cache.find((uint64_t)l * NE + mo->used[ui]);
                        if (!mo->w[ui]) {
                            Job* g = mo->after[ui] = add_job(s, xc->lane[d], K_EXPERTS, l);
                            g->items = mo->C;
                            g->wait = 1;
                            g->cpu = [mo, ui, gate_up](Job&, int i) { gate_up(ui * mo->C + i); };
                            edge(g, sum);
                            s->left++;
                            mo->reads[d].push_back(ui);
                            continue;
                        }

                        cache.hits++;
                    }

                    mo->hits[d].push_back(ui);
                }

                j.items = (int)mo->reads[d].size();
                release(gu);
            };

            rd->cpu = [xc, mo, l, d, prompt = s->prefill > 0](Job&, int i) {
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

    int stage_of(const Model* m) const { return (int)(std::find(stages.begin(), stages.end(), m) - stages.begin()); }

    // Layer l's FFN of a long step after its attention: the routing to the CPU, which plans the lots (count) and adds the stream's
    // jobs; the shared expert, the resident experts' lots and the stream's one after another; the CPU's experts beside them
    Job* long_ffn(Step* s, Model* m, int l, int T, Job* mix, Job*& last_routing, const shared_ptr<Model::LongStep>& ls) {
        auto gpu = [&](Kind k, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m->g, k, l, 0);
            j->gpu = [fn](Job&, void* st) { fn((cudaStream_t)st); };
            return j;
        };

        XCache* xc = m->xc;
        Job* rt = gpu(K_ROUTE, [=](cudaStream_t q) { m->route_long(l, T, q); });
        edge(mix, rt);
        Job* sh = gpu(K_ROUTE, [=](cudaStream_t q) { m->shared_long(l, T, q); });
        edge(rt, sh);
        if (l < NDENSE) {
            Job* cb = gpu(K_COMBINE, [=](cudaStream_t q) { m->combine_long(l, T, {}, q); });
            edge(sh, cb);
            return cb;
        }

        if (last_routing && last_routing->lane == rt->lane)
            edge(last_routing, rt);
        Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
        to_cpu->what = C_TO_CPU;
        to_cpu->aux = (uint32_t)((size_t)T * 2 * TOPK * 4);
        to_cpu->gpu = [m, l, T](Job&, void* st) {
            const size_t A = (size_t)T * TOPK, o = l * m->at();
            CK(cudaMemcpyAsync(m->hids + o, m->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            CK(cudaMemcpyAsync(m->hwts + o, m->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
            CK(cudaMemcpyAsync(m->hslot + l * NE, m->rslot, NE * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
        };
        edge(rt, to_cpu);
        Job* lat = add_job(s, m->g, K_COPY, l, 2);
        lat->what = C_TO_CPU;
        lat->aux = (uint32_t)((size_t)T * DL * 4);
        lat->gpu = [m, T](Job&, void* st) { CK(cudaMemcpyAsync(m->hxf, m->zl, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st)); };
        edge(to_cpu, lat);
        last_routing = lat;

        auto mo = make_shared<Model::Moe>();
        const shared_ptr<Model::Long> g(ls, &ls->l[l]);
        const int own = stage_of(m), ns = (int)stages.size();
        int nw = 0;
        for (CpuLane* c : xc->lane)
            nw += c->workers;
        Job* count = add_job(s, m->cpu, K_ROUTE, l);
        count->urgent = true;
        edge(to_cpu, count);
        Job* up = add_job(s, m->g, K_COPY, l, 1);
        up->what = C_META;
        up->gpu = [m, g](Job& j, void* st) {
            j.aux = (uint32_t)g->n * 4;
            CK(cudaMemcpyAsync(m->xpd, m->xph, (size_t)g->n * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
        };
        edge(count, up);
        Job* gx = gpu(K_EXPERTS, [=](cudaStream_t q) {
            for (const Model::Lot& lot : g->res)
                m->moe_lot(l, lot, xc->L[l].slab, xc->L[l].bytes, q);
        });
        edge(up, gx);
        edge(sh, gx);
        Job* cb = gpu(K_COMBINE, [=, this](cudaStream_t q) {
            vector<const float*> more;
            if (!mo->used.empty())
                more.push_back(m->hyr);
            for (const Model::Part& p : g->parts)
                if (p.on != own && std::find(more.begin(), more.end(), stages[p.on]->hyr) == more.end())
                    more.push_back(stages[p.on]->hyr);
            m->combine_long(l, T, more, q);
        });
        edge(gx, cb);

        count->cpu = [=, this](Job&, int) {
            m->plan_long(l, T, xc->prefill_rows, *g, own);
            g->t0 = now_ns();
            const size_t before = s->jobs.size();
            if (g->ahead && g->last[own] != sh)
                edge(g->last[own], gx);   // (the resident experts after the parts uploaded ahead, whose places in the ring the next ones need)
            g->last[own] = gx;
            stream(s, l, ls, count, l, g->ahead);
            finish_stream(s, m, l, g);
            if (m->xrd && l + 1 < NL) {
                Model* n = &at(l + 1);
                n->look_ahead(l + 1, T, ls->l[l + 1], stage_of(n));
                stream(s, l + 1, ls, count, l, 0);
            }
            s->left += (int)(s->jobs.size() - before);
        };
        Job* ready = add_job(s, m->cpu, K_ROUTE, l);
        ready->prep = [](Job& j) { j.items = 0; };
        edge(count, ready);
        edge(lat, ready);

        // the other GPUs that stream: the latent, routing weights and plan to each, its parts' latent sum back
        g->last.assign(ns, nullptr);
        g->last[own] = sh;
        g->plan = up;
        g->out.assign(ns, cb);
        for (int k = 0; k < ns && m->xrd; k++) {
            Model* h = stages[k];
            if (h == m)
                continue;
            Job* in = add_job(s, h->g, K_COPY, l, 1);
            in->what = C_META;
            in->aux = (uint32_t)((size_t)T * DL * 4);
            in->gpu = [=](Job&, void* st) {
                CK(cudaMemcpyAsync(h->zl, m->hxf, (size_t)T * DL * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
                CK(cudaMemcpyAsync(h->wts, m->hwts + l * m->at(), (size_t)T * TOPK * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
                CK(cudaMemcpyAsync(h->xpd, m->xph, (size_t)g->n * 4, cudaMemcpyHostToDevice, (cudaStream_t)st));
            };
            edge(ready, in);
            Job* q = g->last[k] = add_job(s, h->g, K_ROUTE, l);
            q->gpu = [=](Job&, void* st) {
                CK(cudaMemsetAsync(h->zs, 0, (size_t)T * DL * 4, (cudaStream_t)st));
                cu_quant(xc->L[l].tg, h->zl, T, DL, h->xq, CU_GROUPED);
            };
            edge(in, q);
            Job* back = g->out[k] = add_job(s, h->g, K_COPY, l, 2);
            back->what = C_TO_CPU;
            back->aux = in->aux;
            back->gpu = [=](Job&, void* st) { CK(cudaMemcpyAsync(h->hyr, h->zs, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st)); };
            edge(q, back);
            edge(back, cb);
        }
        if (m->xrd && l == NDENSE) {   // (from the step's start)
            m->look_ahead(l, T, *g, own);
            stream(s, l, ls, nullptr, l, 0);
        }
        Job* sum = cpu_experts(s, m, mo, l, T, ready, [=] { m->routing(*mo, l, T, nw, false, g.get()); });
        edge(sum, cb);
        Job* t = add_job(s, m->cpu, K_ROUTE, l);
        t->prep = [g](Job& j) {
            j.items = 0;
            if (g->nr >= 64 && g->nx)
                Model::learn(Model::cost_r, (float)(now_ns() - g->t0) / g->nr);
        };
        edge(sum, t);
        return cb;
    }

    // The stream of layer l from its part b0 on, a part of the ring at a time: IO workers fill its pinned staging once what was
    // there is uploaded (bundles the DRAM cache holds pinned are uploaded in place, others copied, through it from the files), the
    // h2d stream uploads it once the ring part's previous lots have run, the compute stream runs its lots after the part before
    // it (the resident experts after those uploaded ahead); the combine waits for the last. Its first parts are chosen ahead and added
    // behind the stream of the layer before, so the link has work while attention runs. Called at layer `at` by its count while
    // that runs (null: as the step is planned): neither it nor the resident experts or parts of layer at and later have run then,
    // so edges from them hold; those of layers before have
    void stream(Step* s, int l, const shared_ptr<Model::LongStep>& ls, Job* count, int at, int b0) {
        static constexpr int H = Model::XRH, B = Model::XRB;
        const shared_ptr<Model::Long> g(ls, &ls->l[l]);
        XCache* xc = stages[0]->xc;
        const size_t sb = Model::xr_bytes;
        vector<vector<Job*>> ahead(stages.size());
        for (int b = b0; b < (int)g->parts.size(); b++) {
            const int k = g->parts[b].on;
            Model* m = stages[k];
            Model::Ring& r = ls->ring[k];
            const int h = r.at++ % H, nb = (int)g->parts[b].e.size();
            Job *up0 = r.l[h] < at ? nullptr : r.by[h] == at ? r.up[h] : r.ex[h], *ex0 = r.l[h] < at ? nullptr : r.ex[h];
            uint8_t *hs = m->xrh + (size_t)h * B * sb, *ds = m->xrd + (size_t)h * B * sb;
            Job* rd = add_job(s, xc->io, K_LOAD, l);
            rd->urgent = true;
            rd->items = nb;
            rd->cpu = [=](Job&, int k) {
                const int e = g->parts[b].e[k];
                uint8_t* dst = hs + (size_t)k * sb;
                if (xc->full) {
                    memcpy(dst, xc->preloaded(l, e), xc->L[l].payload());
                    return;
                }

                auto& cache = *xc->dram[xc->dom(e)];
                auto w = cache.find((uint64_t)l * NE + e);
                if (w)
                    cache.hits++;
                else
                    w = xc->bundle(l, e, true, true);
                if (fio::pins.has(w->data()))
                    g->parts[b].pinned[k] = w;
                else
                    memcpy(dst, w->data(), w->size());
            };
            if (count)
                edge(count, rd);
            if (up0)
                edge(up0, rd);

            Job* up = add_job(s, m->g, K_COPY, l, 1);
            up->what = C_XIN;
            up->aux = (uint32_t)(nb * sb);
            up->gpu = [=](Job& j, void* st) {
                for (int k = 0; k < nb; k++) {
                    const auto& w = g->parts[b].pinned[k];
                    const size_t o = (size_t)k * sb;
                    CK(cudaMemcpyAsync(ds + o, w ? w->data() : hs + o, xc->L[l].payload(), cudaMemcpyHostToDevice, (cudaStream_t)st));
                }
                xc->uploaded += j.aux;
            };
            edge(rd, up);
            if (ex0)
                edge(ex0, up);
            if (l > at)   // (a GeForce card has one copy engine: ahead of these, what layer at still copies)
                edge(ls->l[at].out[k], up);
            if (b < g->ahead) {   // (and two of these in flight at most: the layer's routing copy goes between them)
                vector<Job*>& u = ahead[k];
                if (u.size() >= 2) {
                    Job* t = add_job(s, m->cpu, K_ROUTE, l);
                    t->prep = [](Job& j) { j.items = 0; };
                    edge(u[u.size() - 2], t);
                    edge(t, up);
                }
                u.push_back(up);
            }

            Job* ex = add_job(s, m->g, K_EXPERTS, l);
            ex->gpu = [=](Job&, void* st) {
                for (const Model::Lot& lot : g->parts[b].lots)
                    m->moe_lot(l, lot, ds, sb, (cudaStream_t)st);
            };
            edge(up, ex);
            edge(g->last[k], ex);
            if (m == &this->at(l))
                edge(g->plan, ex);
            r.up[h] = up;
            r.ex[h] = g->last[k] = ex;
            r.l[h] = l;
            r.by[h] = count ? at : -1;
        }
    }

    // the edges from layer l's last parts
    void finish_stream(Step* s, Model* m, int l, const shared_ptr<Model::Long>& g) {
        for (size_t k = 0; k < stages.size(); k++)
            if (g->last[k])   // (null: another GPU, without a stream)
                edge(g->last[k], g->out[k]);
        const int own = stage_of(m);
        if (g->nx) {
            Job* t = add_job(s, m->cpu, K_ROUTE, l);
            t->prep = [g, m](Job& j) {
                j.items = 0;
                if (g->nx >= 2 * Model::XRB)
                    Model::learn(Model::cost_x[m->g_dev()], (float)(now_ns() - g->t0) * g->last.size() / g->nx);
            };
            edge(g->last[own], t);
        }

        // the cache may reuse the pinned bundles once every GPU has uploaded its parts
        Job* t = add_job(s, m->cpu, K_ROUTE, l);
        t->prep = [g](Job& j) {
            j.items = 0;
            for (Model::Part& p : g->parts)
                p.pinned = {};
        };
        for (Job* j : g->last)
            if (j)
                edge(j, t);
    }

    // One step of this wave, as qfn::Pipe::plan's (CPU expert policy)
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool mtp = false, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        auto tok = make_shared<vector<int>>();
        auto img = make_shared<vector<const float*>>();
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = M.nc = 0;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = 0;
            M.ckpt[i] = -1;
            g.p0 = p0;
            for (int k = 0; k < 3; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                M.pos[T + k] = p0 + k;
                g.sq->rope(p0 + k, M.rp[T + k]);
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

        if (sig) {   // no Engram history, no drafter: nothing waits on them
            sig->signal(NL);
            sig->signal(NL + 2);
        }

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

        // per stage: the step's metadata, ahead of its first compute job
        vector<vector<Job*>> pre(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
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

        // the Engram rows of each module on IO workers, up to its layer's stage
        Job* eng_up[NG] = {};
        for (int ei = 0; ei < NG; ei++) {
            const int le = m0->elayer[ei];
            Model* pm = &at(le);
            Job* rj = cpun(K_NGRAM, le, nr, [pm, segs, ei](int i) {
                const int r0 = i * Model::ER, r1 = r0 + Model::ER;
                int r = 0;
                for (auto& g : *segs) {
                    const int n = (int)g.tok.size();
                    if (r < r1 && r + n > r0)
                        pm->ngram_rows(g, r, std::max(r0 - r, 0), std::min(r1 - r, n), ei);
                    r += n;
                }
            });

            rj->lane = pm->xc->io;
            eng_up[ei] = copy(*pm, C_NGRAM, le, 1, pm->e[ei], pm->he[ei], (size_t)T * NGH * ED * 4);
            edge(rj, eng_up[ei]);
        }

        Job* last_routing = nullptr;
        shared_ptr<Model::LongStep> ls;
        if (T > PT) {
            ls = make_shared<Model::LongStep>();
            ls->l.resize(NL);
            ls->ring.resize(stages.size());
        }
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);

            // stage boundary: the residual through this stage's pinned staging; bf16 is packed into the sending stage's
            // o scratch and unpacked from the receiving stage's
            if (l == m->l0 && l > 0) {
                Model* src = &at(l - 1);
                const int rf = T > PT ? 0 : residual;   // (the scratch holds a pass)
                const size_t rb = (size_t)T * DR * (rf ? 2 : 4);
                float *sbuf = src->o, *dbuf = m->o;   // scratch of T DR halves
                if (rf) {
                    Job* pack = gpu(*src, K_COPY, l, [src, sbuf, T](cudaStream_t q) { op_to_half(src->R, (uint16_t*)sbuf, (size_t)T * DR, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hR, rf ? (const void*)sbuf : src->R, rb);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)dbuf : m->R, m->hR, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l, [m, dbuf, T](cudaStream_t q) { op_from_half((const uint16_t*)dbuf, m->R, (size_t)T * DR, true, q); });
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

            if (m->eng[l] >= 0) {
                Job* ej = gpu(*m, K_ENGRAM, l, [m, l, T](cudaStream_t q) {
                    if (T > PT)
                        Model::passes(T, [&](int r0, int n) { m->engram(l, n, q, r0); });
                    else
                        m->run(l * 8 + 4, T, q, [=](cudaStream_t sq) { m->engram(l, T, sq); });
                });
                enter(m, ej);
                edge(prev, ej);
                edge(eng_up[m->eng[l]], ej);
                prev = ej;
            }

            Job* mix = nullptr;
            const int nmix = T > PT ? 4 * PT : T;   // (a long step's in jobs of four passes: decoding steps get between them)
            for (int t0 = 0; t0 < T; t0 += nmix) {
                mix = gpu(*m, K_QSA, l, [=](cudaStream_t q) {
                    if (T > PT)
                        Model::passes(std::min(nmix, T - t0), [&](int r0, int n) { m->mixer(l, n, q, t0 + r0); });
                    else
                        m->run(l * 8, T, q, [=](cudaStream_t sq) { m->mixer(l, T, sq); });
                });
                enter(m, mix);
                edge(prev, mix);
                prev = mix;
            }
            chained(mix, l);
            if (T > PT) {
                prev = long_ffn(s, m, l, T, mix, last_routing, ls);
                continue;
            }
            Job* rt = gpu(*m, K_ROUTE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 1, T, q, [=](cudaStream_t sq) { m->route(l, T, sq); }); });
            edge(mix, rt);

            Job* cpu_sum = nullptr;
            Job* gx = nullptr;
            if (l >= NDENSE) {
                if (last_routing && last_routing->lane == rt->lane)
                    edge(last_routing, rt);
                if ((int)m->xc->L[l].ex.size() == NE) {
                    m->xc->n_hit += T * TOPK;
                    m->xc->n_all += T * TOPK;
                } else {
                    Job* to_cpu = add_job(s, m->g, K_COPY, l, 2);
                    to_cpu->what = C_TO_CPU;
                    to_cpu->gpu = [m, l, T](Job&, void* st) {
                        const size_t A = (size_t)T * TOPK, o = l * m->at();
                        CK(cudaMemcpyAsync(m->hids + o, m->ids, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hwts + o, m->wts, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hpos + o, m->pos, A * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                        CK(cudaMemcpyAsync(m->hxf, m->zl, (size_t)T * DL * 4, cudaMemcpyDeviceToHost, (cudaStream_t)st));
                    };

                    to_cpu->aux = (uint32_t)((size_t)T * (3 * TOPK * 4 + DL * 4));
                    edge(rt, to_cpu);
                    last_routing = to_cpu;
                    auto mo = make_shared<Model::Moe>();
                    int nw = 0;
                    for (CpuLane* c : m->xc->lane)
                        nw += c->workers;
                    cpu_sum = cpu_experts(s, m, mo, l, T, to_cpu, [=] { m->routing(*mo, l, T, nw, m->xc->tail && !s->prefill); });
                }

                if (!m->xc->L[l].ex.empty()) {
                    gx = gpu(*m, K_EXPERTS, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 2, T, q, [=](cudaStream_t sq) { m->moe(l, T, sq); }); });
                    edge(rt, gx);
                }
            }

            Job* cb = gpu(*m, K_COMBINE, l, [m, l, T](cudaStream_t q) { m->run(l * 8 + 3, T, q, [=](cudaStream_t sq) { m->combine(l, T, sq); }); });
            edge(gx ? gx : rt, cb);
            if (cpu_sum)
                edge(cpu_sum, cb);
            prev = cb;
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling
        Model* h = &last();
        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K, true);

        if (h->hmind)
            prev = qfn::mind_rows(s, h, stages[0]->cpu, sg, tok, T, D, prev,
                [h](int a, int n, cudaStream_t q) {
                    CK(cudaMemcpyAsync(h->hmind, h->R + (size_t)a * DR, (size_t)n * DR * 4, cudaMemcpyDeviceToHost, q));
                },
                [h](float* x, int n) { h->mix(h->hmind, x, n); });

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
                std::fill(h->htemp, h->htemp + nlog, 1.f);
                for (Seg& g : sg)
                    if (g.sample && g.sq->smp.temp > 0)
                        std::fill(h->htemp + g.lrow0, h->htemp + g.lrow0 + g.nlog, g.sq->smp.temp);
                edge(copy(*h, C_META, -1, 1, h->temp, h->htemp, (size_t)nlog * 4), hd);
                logits_d2h = add_job(s, h->g, K_COPY, -1, 2);
                logits_d2h->what = C_LOGITS;
                logits_d2h->aux = (uint32_t)(nlog * (2 * Model::CCAP + 3) * 4);
                logits_d2h->gpu = [h, nlog](Job&, void* q) {
                    const size_t n = (size_t)nlog * Model::CCAP * 4;
                    CK(cudaMemcpyAsync(h->hccnt, h->ccnt, (size_t)nlog * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hmass, h->mass, (size_t)nlog * 8, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcval, h->cval, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcidx, h->cidx, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                };
            } else {
                logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
            }
            edge(hd, logits_d2h);
            if (!nsample)
                return s;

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

        // the drafter: DS drafts after each sampled segment's last kept token (up to LMAX / DS segments whose drafts stay
        // inside the context); a segment's drafts are those whose confidences' product (the chance all before stood) is
        // mtp_min_p or more. Each block runs on the GPU of its target layer, the hidden rows moving through hdx
        auto ds = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size() && h->has_mtp && mtp; i++)
            if (sg[i].sample && sg[i].sq->mtp_ok && sg[i].p0 + (int)sg[i].tok.size() + DS < CTX && (int)ds->size() < LMAX / DS)
                ds->push_back(i);
        if (ds->empty())
            return s;

        const int n = (int)ds->size() * DS;
        const size_t nx = (size_t)n * D * 4;
        Job* din = add_job(s, stages[0]->cpu, K_MTP, -1);
        din->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_t0 = now_ns();
            h->draft_plan(*segs, *ds, *h->hm);
        };
        edge(smp, din);

        // (the plan's page tables have no more entries than the step's)
        vector<Job*> dmeta(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            dmeta[k] = copy(*stages[k], C_MTP, -1, 1, stages[k]->dmd, h->hdm, meta_bytes(M));
            edge(din, dmeta[k]);
        }

        Job* up = add_job(s, h->g, K_COPY, -1, 1);
        up->what = C_MTP;
        up->aux = (uint32_t)nx;
        up->gpu = [h, n, nx](Job&, void* q) {
            const auto st = (cudaStream_t)q;
            CK(cudaMemcpyAsync(h->dx, h->hdx, nx, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->did, h->hdid, (size_t)n / DS * (DS + 1) * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->drow, h->hdrow, (size_t)n / DS * 4, cudaMemcpyHostToDevice, st));
        };
        edge(din, up);
        Job* fuse = gpu(*h, K_MTP, -1, [h, n](cudaStream_t q) { h->run(4096, n, q, [=](cudaStream_t sq) { h->draft_fuse(n, sq); }); });
        edge(up, fuse);
        prev = fuse;

        Model* cur = h;
        auto move = [&](Model* to) {
            if (to == cur)
                return;
            Job* a = copy(*cur, C_MTP, -1, 2, h->hdx, cur->dx, nx);
            edge(prev, a);
            Job* b = copy(*to, C_MTP, -1, 1, to->dx, h->hdx, nx);
            edge(a, b);
            prev = b;
            cur = to;
        };
        for (int b = 0; b < NDF; b++) {
            Model* m = &at(DFT + 4 * b);
            move(m);
            Job* bj = gpu(*m, K_MTP, DFT + 4 * b, [m, b, n](cudaStream_t q) { m->run(4097 + b, n, q, [=](cudaStream_t sq) { m->draft_block(b, n, sq); }); });
            edge(prev, bj);
            edge(dmeta[std::find(stages.begin(), stages.end(), m) - stages.begin()], bj);
            prev = bj;
        }

        move(h);
        Job* dh = gpu(*h, K_MTP, -1, [h, n](cudaStream_t q) { h->run(4097 + NDF, n, q, [=](cudaStream_t sq) { h->draft_head(n, sq); }); });
        edge(prev, dh);
        Job* down = add_job(s, h->g, K_COPY, -1, 2);
        down->what = C_DRAFTS;
        down->gpu = [h, n](Job&, void* q) {
            CK(cudaMemcpyAsync(h->hdid, h->did, (size_t)n / DS * (DS + 1) * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->hdconf, h->dconf, (size_t)n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };
        edge(dh, down);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);
        to_segs->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_ns = now_ns() - s->mtp_t0;
            for (int g = 0; g < (int)ds->size(); g++) {
                Seg& sq = (*segs)[(*ds)[g]];
                const int* id = h->hdid + g * (DS + 1);
                double stand = 1;
                sq.mdraft = -1;
                sq.mmore.clear();
                sq.mstand.clear();
                for (int i = 0; i < DS && (stand *= h->hdconf[g * DS + i]) >= qfn::mtp_min_p; i++) {
                    if (i)
                        sq.mmore.push_back(id[i + 1]);
                    else
                        sq.mdraft = id[1];
                    sq.mstand.push_back((float)stand);
                }
            }
        };
        edge(down, to_segs);

        return s;
    }
};

}   // namespace hy
