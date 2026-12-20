#pragma once
// Inkling 2 Mini (INK, llama.cpp's inkling2_loop) on the runtime, with QFN's machinery (rt/qfn.h): pipeline stages by
// layer range, one step per wave of segments. Its experts must all be resident (the GPUs hold the whole model). The
// forward pass (RUNTIME.md 2.4; tool/ink_ref.py is a numpy reference):
//   x = RMSNorm(E[tok]); 48 visits of the 24 layers (0 - 5, then 6 - 17 three times, then 18 - 23), each with its own
//   KV and convolution state. A layer's attention and FFN read a softmax mix over the depth (the residual stream and the
//   block inputs: every 6th layer's input starts a block and restarts the stream); passes 2 and 3 of the loop gate a
//   message from the previous pass (its last block input and output) into the attention's and the FFN's inputs.
//   attention: 24 heads over 8 KV heads of 128, no RoPE: a relative-position bias from a 16-wide query per head over
//   1024 distances, an input-dependent sink, a window of 1024 (every 6th layer: global, its q and bias scaled by log
//   position), clipped q and k, normed v, causal short convolutions on k, v and the output, a sigmoid output gate
//   MoE: 8 of 128 experts by sigmoid scores with a bias, SiTU (softcapped SwiGLU), NVFP4 experts' per-expert scales
//   logits = 30 tanh(W_out RMSNorm(mix(blocks, x)) / 30)
// The state of a slot: each window visit's K and V ring and each visit's convolution ring (positional, as DSF's
// windows: a rejected token's rows are overwritten when it runs again). A KV page holds the global visits' K and V rows
// of its 128 positions. DSpark, the package's drafter, on the last stage (Model::spark_*): its window layers' context
// rings and f_rnn rows in the slot, its full layer's context K and V in the pages after the global visits'.
#include "qfn.h"
#include "ink_ops.h"
#include "ink_vision.h"
#include "../model/inkling-2-mini.h"

namespace ink {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, D>;

constexpr int TMAX = MT, LMAX = MS;   // tokens, logit rows a step
constexpr int NBLK = NL / BLK;        // block inputs at most (x0, x6, x12, x18)
constexpr int NVB = 2 * KP * KVD;     // a page's K and V elements of one global visit
constexpr int NWB = INK_RING * 2 * KVD;   // a slot's ring elements of one window visit
constexpr int NRB = INK_NCR * NCH;    // a slot's convolution ring floats of one visit
constexpr int CK_ = 0, CV_ = KVD, CO_ = 2 * KVD, CF_ = 2 * KVD + D;   // the ring's channel offsets: k, v, attention, FFN

// the block inputs a visit's attention mixes (before its own, if it starts one): every BLK-th layer's input, the
// loop's passes each with their own
constexpr int starts(int a, int b) { return b > a ? (b - a + BLK - 1) / BLK : 0; }
constexpr int blocks_at(int v) {
    const int l = layer_of(v);
    return l < CS ? starts(0, l) : l < CE ? starts(0, CS) + starts(CS, l) : starts(0, CE) + starts(CE, l);
}
constexpr int DONE = NVIS + 1;   // a step's chain index once it is done (qfn::Chain: the visits before it)

// One wave's view of one pipeline stage: layers l0 .. l1 - 1 on one GPU (their visits v0 .. v1 - 1; a stage boundary
// never falls inside the loop)
struct Model {
    struct Layer {
        Wt attn_norm, q_norm, k_norm, v_norm;   // window layers: attn_norm; global ones: the three inputs' norms
        Wt wq, wk, wv, wo, wgate, wrel, wsink, kproj, vproj;
        Edit mix_edit;   // the abliteration's edit of wo's output
        Wt qclip, relclip, relb, kconv, vconv, oconv, fconv;
        Wt res_q, ffn_res_q, ffn_norm, router, bias;
        Wt msg_q, down[4], gain[4], forget[4];   // loop layers: the message queries, the q, k, v and FFN gates
        Wt gdn[4], gf[4];                        // in bf16 (gfw): a gate's down rows; its gain and forget rows together
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int v0 = 0, v1 = NVIS;   // visits
    int nslot = 1;
    int npage = 32;

    float eps = 1e-6f, thr = 22.6274f, rthr = 8.f, lalpha = 0.1f, lfloor = 8192.f;
    float beta = 4.f, lbeta = 25.f, rscale = 8.f, cap = 30.f;

    Layer L[NL];
    Wt out_norm, out, out_res_q;
    float* xs = nullptr;   // per layer: the experts' gate/up and down scales, [NL][2][NE] (1 without)
    float* gfw = nullptr;   // the loop gates in bf16, [layer][gate]: down rows [RANK][2 D], gain then forget rows [2 D][RANK]
    vector<float> enorm;   // the embedding's norm (host: the CPU embeds)

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* cur;                  // the residual stream
    float* blk;                  // the block inputs [NBLK][T2][D]
    float* pre;                  // the loop's input (the prelude's output)
    float* bank;                 // the previous pass's last block input and output [2][T2][D]
    float* msg;                  // the messages [4][T2][D]
    float* xin;                  // the attention's q, k, v inputs [3][T2][D]
    float *cat, *gd, *gg;        // a loop gate's input, its rank-64 rows (3 gates'), its gain and forget rows
    float* gss;                  // decode rows' gates: their sums of squares (ink_gates)
    float *q, *kr, *vr, *r, *gate, *sink, *kt, *vt, *o, *ao;
    float *xf, *lg, *wts, *gu, *hh, *yd, *yg;
    int *ids, *pos, *rows, *ng, *gslot, *goff, *tiles, *nmiss;
    float *hb, *mh;   // the head's rows: the logit rows' blocks and stream, their mix
    float* logits = nullptr;
    Meta* md;
    CuAct act{};
    CuAct actk{}, actv{};   // a global or gated visit's k and v inputs quantized, beside q's in act (parallel projections)

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements)
    float* ring = nullptr;   // the convolution rings [slot][visit][INK_NCR][NCH]
    void* wkv = nullptr;     // the window visits' K and V rings [slot][window visit][INK_RING][K, V][KVD], format kvt
    void* kvp = nullptr;     // [page][global visit][K, V][KP][KVD], format kvt
    int kvt = KV_F16;
    int sfmt = 2, n2 = 0, nbuf = 2;   // (no recurrent state buffers: the rings are positional)
    size_t sR = 0, sW = 0;            // per slot: convolution ring floats, K / V ring elements
    int vidx[NVIS] = {};              // a visit's index among the stage's window visits, or its global ones
    int nwin = 0, nglob = 0;
    bool has_mtp = false;
    vector<int> dvoc;

    // ---- DSpark (RUNTIME.md 2.4), on the last stage
    struct SLayer {
        Wt attn_norm, wq, wk, wv, wo, q_norm, k_norm, ffn_norm, gate, up, down;
        Wt kc, vc, kc_norm, mix, cnorm;   // its context K and V, from its mix of the features (normed)
    };
    SLayer SB[SNB];
    Wt s_mmix, s_mnorm, s_onorm;     // the Markov head's mix of the features (f_rnn) and its norm; the output norm
    Wt s_w1, s_w2, s_b2, s_jw, s_jb;   // the Markov head: token rows, bias head, its recurrent joint projection
    vector<float> s_anorm, s_mask;   // the first row's embedding norm, the other rows (host: the CPU builds blocks)
    float* sfeat = nullptr;   // the target features of the step's rows [SFT][T2][D] (a stage with any of them)
    float* smx = nullptr;     // their mixes [SNB + 1][T2][D]
    float *skc, *svc;         // a layer's context K and V rows [T2][KVD]
    void* sring = nullptr;    // the window layers' context K and V [slot][2][INK_RING][K, V][KVD], format kvt
    float* sfr = nullptr;     // f_rnn rows [slot][INK_NCR][D]
    size_t sS = 0;            // sring elements a slot
    float *dx, *dxn, *dq, *dk, *dvv, *dao, *dg, *du;          // the draft rows (up to LMAX)
    float* dsp = nullptr;                                     // their attention's split partials (ink_sattn)
    float *dst, *djn, *djo, *dmk, *dbias, *dconf, *dscr;     // the Markov head: state, input, gates, mk, columns, chances
    int* ddid = nullptr;                                     // the drafts [SBS][INK_NDM] (row 0: the sampled tokens)
    Meta *smd = nullptr, *hsm = nullptr;                     // the draft rows' meta (device, pinned)
    float *hsx = nullptr, *hsconf = nullptr, *hF = nullptr;  // pinned: the draft rows, chances, the features' carry
    int* hsdid = nullptr;
    // a draft's chance to stand: the share of verified drafts with its probability that stood (10 bins, from a prior
    // of p^2; the drafter's probabilities run high); each slot's latest drafts' probabilities, for the step verifying them
    struct Calib {
        std::mutex mu;
        double n[10], a[10];
        Calib() {
            for (int b = 0; b < 10; b++) {
                const double p = (b + 0.5) / 10;
                n[b] = 8;
                a[b] = 8 * p * p;
            }
        }
        float at(float p) {
            lock_guard l(mu);
            const int b = std::clamp((int)(p * 10), 0, 9);
            return (float)(a[b] / n[b]);
        }
        void add(float p, bool stood) {
            lock_guard l(mu);
            const int b = std::clamp((int)(p * 10), 0, 9);
            n[b]++;
            a[b] += stood;
            if (n[b] > 2000) {
                n[b] /= 2;
                a[b] /= 2;
            }
        }
    } cal;
    vector<std::array<float, SBS>> sraw;
    bool spark() const { return has_mtp && l1 == NL; }
    bool feat_here() const {
        for (int v : SFV)
            if (v >= v0 && v < v1)
                return true;
        return false;
    }

    // ---- pinned host staging
    float* hX;   // the embedding rows, or the previous stage's carry
    float* hlogits = nullptr;
    float* hmind = nullptr;   // rows for Residual view (last stage)
    Meta* hm;

    int graph_max = 16;
    GraphCache graphs;

    static constexpr int ER = 16;                     // embedding rows per work item
    static constexpr int MMA_T = 64;                  // tokens a step from which the experts run on the tensor cores
    static constexpr size_t A2 = (TMAX + 2) * TOPK;   // routing entries
    static constexpr size_t CARRY = 1 + NBLK;         // rows a token carries over a stage boundary: cur, the blocks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {
        v0 = visit_of(l0, 0);
        v1 = l1 >= NL ? NVIS : visit_of(l1, 0);
        for (int vv = v0; vv < v1; vv++)
            vidx[vv] = global_layer(layer_of(vv)) ? nglob++ : nwin++;
    }

    // the first visit of layer l in pass p
    static int visit_of(int l, int p) { return l < CS ? l : l < CE ? CS + p * (CE - CS) + l - CS : l + (NP - 1) * (CE - CS); }
    int nvis() const { return v1 - v0; }

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    void sizes() {
        sR = (size_t)nvis() * NRB;
        sW = (size_t)nwin * NWB;
        sS = spark() ? (size_t)2 * INK_RING * 2 * KVD : 0;
    }

    int npv() const { return nglob + spark(); }   // K / V regions a page: the global visits', DSpark's
    size_t page_elems() const { return (size_t)npv() * NVB; }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t kb = kv_bytes(kvt);
        ring = dv(nslot * sR + 1, "Convolution rings");
        wkv = dv((nslot * sW * kb + 3) / 4 + 1, "KV cache: window rings");
        kvp = dv(((size_t)npage * page_elems() * kb + 3) / 4 + 1, "KV cache");
        if (spark()) {
            sring = dv((nslot * sS * kb + 3) / 4 + 1, "DSpark: context rings");
            sfr = dv((size_t)nslot * INK_NCR * D + 1, "DSpark: f_rnn rows");
        }
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sizes();
        ring = w0.ring;
        wkv = w0.wkv;
        kvp = w0.kvp;
        sring = w0.sring;
        sfr = w0.sfr;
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
        cur = dv(T2 * D, "workspace: cur");
        blk = dv(NBLK * T2 * D, "workspace: blocks");
        pre = dv(T2 * D, "workspace: pre");
        bank = dv(2 * T2 * D, "workspace: bank");
        msg = dv(4 * T2 * D, "workspace: messages");
        xin = dv(3 * T2 * D, "workspace: attention inputs");
        cat = dv(T2 * 2 * D, "workspace: gate input");
        gd = dv(3 * T2 * RANK, "workspace: gate rank");
        gg = dv(T2 * 2 * D, "workspace: gain and forget");
        gss = dv(3 * INK_GTM * 4 * D / INK_GU, "workspace: gate norms");
        q = dv(T2 * AH * HD, "workspace: q");
        kr = dv(T2 * KVD, "workspace: k raw");
        vr = dv(T2 * KVD, "workspace: v raw");
        r = dv(T2 * AH * NREL, "workspace: r");
        gate = dv(T2 * AH * HD, "workspace: gate");
        sink = dv(T2 * AH, "workspace: sink");
        kt = dv(T2 * AKV * NC, "workspace: k taps");
        vt = dv(T2 * AKV * NC, "workspace: v taps");
        o = dv(T2 * AH * HD, "workspace: o");
        ao = dv(T2 * D, "workspace: ao");
        xf = dv(T2 * D, "workspace: xf");
        lg = dv(T2 * NE, "workspace: lg");
        yg = dv(T2 * D, "workspace: yg");
        if (l0 < CE && l1 > CS)
            gfw = dv((size_t)(CE - CS) * 4 * 2 * D * RANK, "Loop gates");
        if (has_mtp && (spark() || feat_here()))
            sfeat = dv(SFT * T2 * D, "DSpark: features");
        if (spark()) {
            smx = dv((SNB + 1) * T2 * D, "DSpark: feature mixes");
            skc = dv(T2 * KVD, "DSpark: context K");
            svc = dv(T2 * KVD, "DSpark: context V");
            const size_t R = LMAX;
            dx = dv(R * D, "DSpark: rows");
            dxn = dv(R * D, "DSpark: rows");
            dq = dv(R * AH * HD, "DSpark: q");
            dk = dv(R * KVD, "DSpark: k");
            dvv = dv(R * KVD, "DSpark: v");
            dao = dv(R * AH * HD, "DSpark: attention");
            dsp = dv((size_t)INK_SSPLIT * AKV * SBS * (AH / AKV) * (HD + 2), "DSpark: attention");
            dg = dv(R * SFF, "DSpark: FFN");
            du = dv(R * SFF, "DSpark: FFN");
            dst = dv(INK_NDM * SMR, "DSpark: Markov head");
            djn = dv(INK_NDM * (2 * SMR + 2 * D), "DSpark: Markov head");
            djo = dv(INK_NDM * 3 * SMR, "DSpark: Markov head");
            dmk = dv(INK_NDM * SMR, "DSpark: Markov head");
            dbias = dv((size_t)INK_NDM * NVU, "DSpark: Markov head");
            dconf = dv(SBS * INK_NDM, "DSpark: drafts");
            dscr = dv(INK_NDM * ARGMAX_SCRATCH, "DSpark: drafts");
            ddid = (int*)dv(SBS * INK_NDM, "DSpark: drafts");
            smd = (Meta*)dv(sizeof(Meta) / 4, "DSpark: draft rows");
        }
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            hb = dv((NBLK + 1) * LMAX * (size_t)D, "workspace: hb");
            mh = dv(LMAX * (size_t)D, "workspace: mh");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        xs = dv((size_t)NL * 2 * NE, "Expert scales");
        act.q = (int8_t*)dv(A2 * FF / 4 + T2 * AH * HD / 4, "workspace: act.q");
        act.s = dv(A2 * FF / 16 + T2 * AH * HD / 16, "workspace: act.s");
        act.m = dv(A2 * FF / 16 + T2 * AH * HD / 16, "workspace: act.m");
        for (CuAct* x : { &actk, &actv }) {
            x->q = (int8_t*)dv(T2 * D / 4, "workspace: act.q");
            x->s = dv(T2 * D / 16, "workspace: act.s");
            x->m = dv(T2 * D / 16, "workspace: act.m");
        }
        wts = dv(A2, "workspace: wts");
        gu = dv(A2 * 2 * FF, "Expert gate/up rows");
        hh = dv(A2 * FF, "Expert hidden rows");
        yd = dv(A2 * D, "Expert output rows");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        tiles = (int*)dv(cu_mma_tiles_ints(NE, T2 * TOPK), "workspace: tiles");
        nmiss = (int*)dv(1, "workspace: nmiss");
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

    static size_t pinned_bytes(bool last) {
        const size_t T2 = TMAX + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) + (g_mind.wanted() ? Mind::STEP * (size_t)D : 0) : 0;
        const size_t spark = last ? T2 * (SFT - 1) * D + LMAX * D + 2 * SBS * INK_NDM : 0;   // (DSpark's, if it runs)
        return (T2 * CARRY * D + head + spark) * 4 + 2 * sizeof(Meta) + (4u << 20);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        const string a = "inkling2_loop.";
        eps = (float)m.hpf(a + "attention.layer_norm_rms_epsilon");
        thr = (float)m.hpf(a + "attention.qk_clip");
        rthr = (float)m.hpf(a + "attention.relative_clip");
        lalpha = (float)m.hpf(a + "attention.log_scale_alpha");
        lfloor = (float)m.hpf(a + "attention.log_scale_floor");
        beta = (float)m.hpf(a + "activation.situ_beta");
        lbeta = (float)m.hpf(a + "activation.situ_linear_beta");
        rscale = (float)m.hpf(a + "expert_weights_scale");
        cap = (float)m.hpf(a + "final_logit_softcapping");

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            if (global_layer(l)) {
                lw.q_norm = w(b + "attn_q_inp_norm.weight");
                lw.k_norm = w(b + "attn_k_inp_norm.weight");
                lw.v_norm = w(b + "attn_v_inp_norm.weight");
                lw.kproj = w(b + "attn_k_conv_proj.weight");
                lw.vproj = w(b + "attn_v_conv_proj.weight");
            } else {
                lw.attn_norm = w(b + "attn_norm.weight");
            }
            lw.wq = w(b + "attn_q.weight");
            lw.wk = w(b + "attn_k.weight");
            lw.wv = w(b + "attn_v.weight");
            lw.wo = w(b + "attn_output.weight");
            lw.mix_edit = tc.edit(l, "attn");
            lw.wgate = w(b + "attn_gate.weight");
            lw.wrel = w(b + "attn_rel.weight");
            lw.wsink = w(b + "attn_sink_proj.weight");
            lw.qclip = w(b + "attn_q_clip.weight");
            lw.relclip = w(b + "attn_rel_clip.weight");
            lw.relb = w(b + "attn_rel_bias.weight");
            lw.kconv = w(b + "attn_k_conv.weight");
            lw.vconv = w(b + "attn_v_conv.weight");
            lw.oconv = w(b + "attn_post_conv.weight");
            lw.fconv = w(b + "ffn_post_conv.weight");
            if (l > 0)
                lw.res_q = w(b + "attn_res_query.weight");
            lw.ffn_res_q = w(b + "ffn_res_query.weight");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.router = w(b + "ffn_gate_inp.weight");
            lw.bias = w(b + "exp_probs_b.bias");
            if (l >= CS && l < CE) {
                static const char* c[4] = { "q", "k", "v", "ffn" };
                lw.msg_q = w(b + "loop_msg_query.weight");
                for (int i = 0; i < 4; i++) {
                    lw.down[i] = w(b + "loop_" + c[i] + "_ctrl_down.weight");
                    lw.gain[i] = w(b + "loop_" + c[i] + "_ctrl_gain.weight");
                    lw.forget[i] = w(b + "loop_" + c[i] + "_ctrl_forget.weight");
                }
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
            out_res_q = w("output_res_query.weight");
        }
        if (spark()) {
            for (int b = 0; b < SNB; b++) {
                const string p = "mtp.blk." + to_string(b) + ".";
                SLayer& sl = SB[b];
                sl.attn_norm = w(p + "attn_norm.weight");
                sl.wq = w(p + "attn_q.weight");
                sl.wk = w(p + "attn_k.weight");
                sl.wv = w(p + "attn_v.weight");
                sl.wo = w(p + "attn_output.weight");
                sl.q_norm = w(p + "attn_q_norm.weight");
                sl.k_norm = w(p + "attn_k_norm.weight");
                sl.ffn_norm = w(p + "ffn_norm.weight");
                sl.gate = w(p + "ffn_gate.weight");
                sl.up = w(p + "ffn_up.weight");
                sl.down = w(p + "ffn_down.weight");
                sl.kc = w(p + "attn_k_ctx.weight");
                sl.vc = w(p + "attn_v_ctx.weight");
                sl.kc_norm = w(p + "attn_k_ctx_norm.weight");
                sl.mix = w(p + "ctx_mix.weight");
                sl.cnorm = w(p + "ctx_norm.weight");
            }
            s_mmix = w("mtp.markov_ctx_mix.weight");
            s_mnorm = w("mtp.markov_ctx_norm.weight");
            s_onorm = w("mtp.output_norm.weight");
            s_w1 = w("mtp.markov_w1.weight");
            s_w2 = w("mtp.markov_w2.weight");
            s_b2 = w("mtp.markov_w2.bias");
            s_jw = w("mtp.joint_proj.weight");
            s_jb = w("mtp.joint_proj.bias");
            s_anorm.resize(D);
            m.get("mtp.token_embd_norm.weight").read(0, D * 4, s_anorm.data());
            s_mask.resize((size_t)(SBS - 1) * D);
            sraw.assign(nslot, {});
            m.get("mtp.mask_embd.weight").read(0, s_mask.size() * 4, s_mask.data());
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));

        // the experts' scales (NVFP4's per-expert second scale; 1 for the other formats) to the GPU
        vector<float> sc((size_t)NL * 2 * NE, 1.f);
        for (int l = 0; l < NL; l++)
            for (int k = 0; k < 2; k++) {
                const string n = "blk." + to_string(l) + (k ? ".ffn_down_exps.scale" : ".ffn_gate_up_exps.scale");
                if (const Tensor* t = m.find(n))
                    t->read(0, NE * 4, &sc[((size_t)l * 2 + k) * NE]);
            }
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        CK(cudaMemcpy(xs, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
        // the loop gates in bf16 (Q8's are; the other packages' f32 ones hold bf16 values, so exactly): each gate's down
        // rows, then its gain rows and its forget rows (one GEMV)
        auto to16 = [](const Wt& s, uint16_t* d) { ink_to16(s.p, s.type == fb::T_BF16 ? 2 : 0, d, 2, (size_t)s.K * s.N, 0); };
        for (int l = std::max(l0, CS); l < std::min(l1, CE); l++)
            for (int c = 0; c < 4; c++) {
                Layer& lw = L[l];
                const int ty = fb::T_BF16;
                const size_t n = (size_t)2 * D * RANK;   // elements of the down rows, and of the gain and forget rows
                uint16_t* d = (uint16_t*)gfw + ((size_t)(l - CS) * 4 + c) * 2 * n;
                to16(lw.down[c], d);
                to16(lw.gain[c], d + n);
                to16(lw.forget[c], d + n + n / 2);
                lw.gdn[c] = { (const uint8_t*)d, ty, 2 * D * 2, 2 * D, RANK };
                lw.gf[c] = { (const uint8_t*)(d + n), ty, RANK * 2, RANK, 2 * D };
            }
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(d0));
        enorm.resize(D);
        m.get("token_embd_norm.weight").read(0, D * 4, enorm.data());

        const size_t T2 = TMAX + 2;
        auto hp = [&](size_t n, const char* label) {
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hX = hp(T2 * CARRY * D, "staging: hX");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
            if (g_mind.wanted())
                hmind = hp(Mind::STEP * (size_t)D, "staging: Residual view");
        }
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
        if (spark()) {
            hsm = (Meta*)hp(sizeof(Meta) / 4, "staging: DSpark");
            hsx = hp(LMAX * D, "staging: DSpark");
            hsconf = hp(SBS * INK_NDM, "staging: DSpark");
            hsdid = (int*)hp(SBS * INK_NDM, "staging: DSpark");
            hF = hp(T2 * (SFT - 1) * D, "staging: DSpark");
        }
    }

    // nothing to clear: every state row is written before it is read
    void reset(int, cudaStream_t) {}

    // ---- CUDA graphs: the stage's visits STAGE (each visit vv * 8 when a prompt chunk chains them), the head NVIS * 8
    // (+ 6 with candidates), DSpark's context NVIS * 8 + 7 and its pass NVIS * 8 + 5

    void clear_graphs() { graphs.clear(); }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key % 1024);
    }

    static constexpr int STAGE = NVIS * 8 + 1;

    void visits(int T, cudaStream_t st) {
        for (int vv = v0; vv < v1; vv++)
            visit(vv, T, st);
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        run(STAGE, T, st, [&](cudaStream_t sq) { visits(T, sq); });
        if (l1 == NL && T <= LMAX) {
            run(NVIS * 8, T, st, [&](cudaStream_t sq) { head(T, sq); });
            run(NVIS * 8 + 6, T, st, [&](cudaStream_t sq) { head_cand(T, sq); });
        }
        if (spark()) {
            run(NVIS * 8 + 7, T, st, [&](cudaStream_t sq) { spark_seed(T, sq); });
            if (T % SBS == 0)
                run(NVIS * 8 + 5, T, st, [&](cudaStream_t sq) { spark_pass(T / SBS, sq); });
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T: float weights by op_gemvf (few outputs and rows ink_gemv_n, bf16 decode sizes op_gemvb),
    // quantized ones by fbcu
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr, bool quantized = false,
              const CuAct* qa = nullptr) {
        const CuAct& a = qa ? *qa : act;   // the activations (quantized: already there)
        const auto fl = [](int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; };
        const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
        if (fl(wt.type) && wt.N <= 128 && M <= 32 && wt.K % 8 == 0) {   // the router, the sinks
            ink_gemv_n(wt.p, ft, X, Y, M, wt.N, wt.K, st);
            return;
        }
        if (wt.type == fb::T_BF16 && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (wt.type == fb::T_F32 && M > 8 && wt.N >= 1024 && wt.K % 16 == 0) {   // f32 weights at many rows
            ink_sgemm((const float*)wt.p, X, Y, M, wt.N, wt.K, st);
            return;
        }
        if (fl(wt.type)) {
            op_gemvf(wt.p, ft, X, Y, M, wt.N, wt.K, st);
            return;
        }

        if (!quantized && (!prev || fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type)))
            cu_quant(wt.type, X, M, wt.K, a);
        // the GEMV takes up to 8 rows a pass, each pass reading the weights again: more rows on the tensor cores, in
        // tiles of 32 rows up to 32
        cu_gemm(wt.type, wt.p, wt.ld, a, Y, M, wt.N, wt.K, M <= 8 ? CU_GEMV : M <= 32 ? CU_MMA32 : CU_MMA);
    }

    float* ring_at(int vv, int ch) const { return ring + (size_t)(vv - v0) * NRB + ch; }
    InkKV kv_of(int vv) const {
        if (global_layer(layer_of(vv)))
            return { kvp, 0, npv(), vidx[vv], kvt };
        return { (uint8_t*)wkv + (size_t)vidx[vv] * NWB * kv_bytes(kvt), sW, 0, 0, kvt };
    }
    static const float* fp(const Wt& t) { return (const float*)t.p; }

    // layer l's gates c0 .. c0 + nc - 1: y[c] = x[c] - tanh(forget) x[c] + tanh(gain) msg_c (m + c S), then RMS-normed
    // with nw[c] (if given); only y[0] may be x[0]. Decode rows all at once (ink_gates), prompt chunks a gate at a time
    void gates(int l, int c0, int nc, const float* const* x, float* const* y, const float* m, const float* const* nw, int T,
               cudaStream_t st) {
        Layer& lw = L[l];
        const size_t S = (size_t)(TMAX + 2) * D;
        if (T <= INK_GTM) {
            InkGates g{};
            for (int c = 0; c < nc; c++) {
                g.x[c] = x[c];
                g.y[c] = y[c];
                g.m[c] = m + c * S;
                g.wd[c] = lw.gdn[c0 + c].p;
                g.wg[c] = lw.gf[c0 + c].p;
                g.nw[c] = nw[c];
            }
            ink_gates(g, nc, gd, gss, eps, T, st);
            return;
        }

        for (int c = 0; c < nc; c++)   // (each copy before y[0] changes)
            if (y[c] != x[c])
                op_copy(y[c], x[c], (size_t)T * D, st);
        for (int c = 0; c < nc; c++) {
            ink_gate_in(y[c], m + c * S, cat, T, st);
            gemm(lw.gdn[c0 + c], cat, gd, T, st);
            gemm(lw.gf[c0 + c], gd, gg, T, st);
            ink_gate_out(y[c], m + c * S, gg, nw[c], eps, T, st);
        }
    }

    // one visit: attention, then the FFN
    void visit(int vv, int T, cudaStream_t st) {
        const int l = layer_of(vv), p = pass_of(vv), nb = blocks_at(vv);
        const bool glob = global_layer(l), loop = l >= CS && l < CE, msgs = p > 0;
        Layer& lw = L[l];
        const size_t T2 = TMAX + 2, S = T2 * D;
        for (int k = 0; k < SFT - 1 && sfeat; k++)   // DSpark's features: the stream at this visit's input
            if (vv == SFV[k])
                op_copy(sfeat + k * S, cur, (size_t)T * D, st);

        // the loop's boundaries: its input, and each later pass's message bank and fresh start
        if (loop && l == CS) {
            if (!p) {
                op_copy(pre, cur, (size_t)T * D, st);
            } else {
                op_copy(bank, blk + 2 * S, (size_t)T * D, st);
                op_copy(bank + S, cur, (size_t)T * D, st);
                op_copy(cur, pre, (size_t)T * D, st);
            }
        }
        if (msgs) {   // the q, k, v and FFN messages: a mix of the bank (beside the attention's mix: a graph branch)
            cu_mark(CU_FORK);
            ink_mix(bank, 1, S, bank + S, fp(lw.msg_q), 4, msg, S, InkNorm{}, T, st);
            cu_mark(CU_BRANCH);
        }

        // the attention's inputs: the depth mix (one for a window layer, q / k / v for a global one) and its norms; with
        // messages the norms follow the gates
        float* xq = xin;
        float *xk = xin + S, *xv = xin + 2 * S;
        const float* an[3] = { glob ? fp(lw.q_norm) : fp(lw.attn_norm), glob ? fp(lw.k_norm) : fp(lw.attn_norm),
                               glob ? fp(lw.v_norm) : fp(lw.attn_norm) };
        const InkNorm mn = msgs ? InkNorm{} : InkNorm{ { an[0], an[1], an[2] }, eps };
        if (l > 0)
            ink_mix(blk, nb, S, cur, fp(lw.res_q), glob ? 3 : 1, xin, S, mn, T, st);
        else   // layer 0: its input as it is (a window layer outside the loop)
            op_rms(cur, D, xin, D, an[0], 1, T, D, eps, st);
        if (msgs)
            cu_mark(CU_JOIN);
        if (msgs) {   // the q, k and v gates (a window layer's all from its one mix)
            const float* gx[3] = { xq, glob ? xk : xq, glob ? xv : xq };
            float* gy[3] = { xq, xk, xv };
            gates(l, 0, 3, gx, gy, msg, an, T, st);
        }
        if (!glob && !msgs)
            xk = xv = xq;

        // q, k, v, r, the gate and the sinks; k and v through their convolutions (global layers: with input taps) into
        // the KV; the attention; its output through its convolution into the stream. Decode rows whose projections share
        // an activation format: each distinct input quantized (k's and v's into their own buffers), then the six at once
        // (graph branches; the GEMV paths only, as the MMA's split-K workspace is shared)
        const int qf = cu_act(lw.wq.type);
        if (T <= 8 && qf >= 0 && cu_act(lw.wgate.type) == qf && cu_act(lw.wrel.type) == qf && cu_act(lw.wk.type) == qf &&
            cu_act(lw.wv.type) == qf) {
            const CuAct* ak = xk == xq ? &act : &actk;
            const CuAct* av = xv == xq ? &act : &actv;
            cu_quant(lw.wq.type, xq, T, D, act);
            if (xk != xq)
                cu_quant(lw.wk.type, xk, T, D, actk);
            if (xv != xq)
                cu_quant(lw.wv.type, xv, T, D, actv);
            cu_mark(CU_FORK);
            gemm(lw.wq, xq, q, T, st, nullptr, true);
            cu_mark(CU_BRANCH);
            gemm(lw.wgate, xq, gate, T, st, nullptr, true);
            cu_mark(CU_BRANCH);
            gemm(lw.wrel, xq, r, T, st, nullptr, true);
            cu_mark(CU_BRANCH);
            gemm(lw.wsink, xq, sink, T, st);
            cu_mark(CU_BRANCH);
            gemm(lw.wk, xk, kr, T, st, nullptr, true, ak);
            if (glob)
                gemm(lw.kproj, xk, kt, T, st);
            cu_mark(CU_BRANCH);
            gemm(lw.wv, xv, vr, T, st, nullptr, true, av);
            if (glob)
                gemm(lw.vproj, xv, vt, T, st);
            cu_mark(CU_JOIN);
        } else {
            gemm(lw.wq, xq, q, T, st);
            gemm(lw.wgate, xq, gate, T, st, &lw.wq);
            gemm(lw.wrel, xq, r, T, st, &lw.wgate);
            gemm(lw.wsink, xq, sink, T, st, &lw.wrel);
            gemm(lw.wk, xk, kr, T, st, xk == xq ? &lw.wrel : nullptr);
            gemm(lw.wv, xv, vr, T, st, xv == xk ? &lw.wk : nullptr);
            if (glob) {
                gemm(lw.kproj, xk, kt, T, st);
                gemm(lw.vproj, xv, vt, T, st);
            }
        }
        const float s1 = 1.f / sqrtf((float)NC + 1), s2 = 1.f / sqrtf(2.f * NC + 1);
        ink_kvq(kr, vr, ring_at(vv, CK_), sR, fp(lw.kconv), fp(lw.vconv), glob ? kt : nullptr, glob ? vt : nullptr, glob ? s2 : s1, q, r,
                fp(lw.qclip), fp(lw.relclip), thr, rthr, eps, glob, lalpha, lfloor, kv_of(vv), T, md, st);
        const bool oq =
            ink_attn(q, r, sink, fp(lw.relb), kv_of(vv), glob, gate, o, T, md, cu_act(lw.wo.type) == 32 << 8 ? act : CuAct{}, st);
        gemm(lw.wo, o, ao, T, st, nullptr, oq);   // (oq: o quantized by the attention)
        op_edit(ao, D, lw.mix_edit, T, D, st);
        const bool push = l % BLK == 0;   // a block's first layer: its input joins the blocks, the stream restarts
        ink_ores(ao, ring_at(vv, CO_), sR, fp(lw.oconv), s1, cur, push ? blk + nb * S : nullptr, T, md, st);

        // the FFN: its depth mix and norm (or message and norm), routing, the experts, the convolution, the residual
        ink_mix(blk, nb + push, S, cur, fp(lw.ffn_res_q), 1, xf, S, msgs ? InkNorm{} : InkNorm{ { fp(lw.ffn_norm) }, eps }, T, st);
        if (msgs) {
            const float* fx[1] = { xf };
            float* fy[1] = { xf };
            const float* fn[1] = { fp(lw.ffn_norm) };
            gates(l, 3, 1, fx, fy, msg + 3 * S, fn, T, st);
        }
        const XCache::Layer& xl = xc->L[l];
        const float* gs = xs + (size_t)l * 2 * NE;
        cu_mark(CU_FORK);   // the routing beside the experts' input quantization (graph branches)
        gemm(lw.router, xf, lg, T, st);
        ink_route(lg, fp(lw.bias), rscale, gs + NE, T, ids, wts, xl.dslot, ng, gslot, goff, rows, pos, nmiss, st);
        cu_mark(CU_BRANCH);
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        if (xl.tg != fb::T_BF16)
            cu_quant(xl.tg, xf, T, D, act, mma ? CU_GROUPED : CU_AUTO);
        cu_mark(CU_JOIN);
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        if (mma)
            cu_mma_tiles(xl.tg, D, ng, goff, gmax, tiles);
        if (xl.tg == fb::T_BF16) {
            ink_gemv_bf16_grouped(xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, xf, gu, 2 * FF, D, st);
        } else {
            if (mma)
                cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, tiles, gslot, goff, rows, gmax, A, act, gu, 2 * FF, D);
            else
                cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        }
        const int qd = xl.td == fb::T_BF16 || (mma && cu_fp4(xl.td, FF)) ? 0 : cu_act(xl.td);
        const int fq = (qd >> 8) <= 128 ? qd : 0;   // the down rows quantized by ink_situ
        ink_situ(gu, hh, ids, pos, gs, beta, lbeta, T, act, fq, st);
        const uint8_t* wd = xl.slab + 2 * FF * xl.ldg;
        if (xl.td == fb::T_BF16) {
            ink_gemv_bf16_grouped(wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, hh, yd, D, FF, st);
        } else {
            if (!fq)
                cu_quant(xl.td, hh, A, FF, act, mma ? CU_GROUPED : CU_AUTO);
            if (mma && cu_fp4(xl.td, FF) != cu_fp4(xl.tg, D))
                cu_mma_tiles(xl.td, FF, ng, goff, gmax, tiles);
            if (mma)
                cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, tiles, gslot, goff, nullptr, gmax, A, act, yd, D, FF);
            else
                cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        }
        ink_fres(yd, pos, wts, yg, ring_at(vv, CF_), sR, fp(lw.fconv), s1, cur, T, md, st);
        ink_keep(kr, vr, ao, yg, ring_at(vv, 0), sR, T, md, st);

        // FB_INK_DUMP=<prefix> (with --graphs 0): each step's stream after visit vv into <prefix>.<T>.<vv>.f32, for
        // tool/ink_ref.py --dump
        static const char* dump = getenv("FB_INK_DUMP");
        if (dump && T > graph_max) {
            vector<float> h((size_t)T * D);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), cur, h.size() * 4, cudaMemcpyDeviceToHost));
            char path[512];
            snprintf(path, sizeof path, "%s.%d.%02d.f32", dump, T, vv);
            if (FILE* f = fopen(path, "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
    }

    // rows a .. a + n - 1 as the head reads them before its norm, their depth mix, to hmind by way of mh (Residual view)
    void mind(int a, int n, cudaStream_t st) {
        static_assert(Mind::STEP <= LMAX);
        const size_t S = (size_t)(TMAX + 2) * D, o = (size_t)a * D;
        ink_mix(blk + o, NBLK, S, cur + o, fp(out_res_q), 1, mh, (size_t)LMAX * D, InkNorm{}, n, st);
        CK(cudaMemcpyAsync(hmind, mh, (size_t)n * D * 4, cudaMemcpyDeviceToHost, st));
    }

    void head(int nlog, cudaStream_t st) {
        const size_t S = (size_t)(TMAX + 2) * D, LS = (size_t)LMAX * D;
        for (int b = 0; b < NBLK; b++)
            op_gather_rows(blk + b * S, D, nlog, hb + b * LS, md, st);
        op_gather_rows(cur, D, nlog, hb + NBLK * LS, md, st);
        ink_mix(hb, NBLK, LS, hb + NBLK * LS, fp(out_res_q), 1, mh, LS, InkNorm{ { fp(out_norm) }, eps }, nlog, st);
        gemm(out, mh, logits, nlog, st);
        ink_softcap(logits, nlog, NV, NVU, cap, st);
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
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

        const float* vl = hcval + (size_t)r * CCAP;
        const int* t = hcidx + (size_t)r * CCAP;
        thread_local vector<int> o_;
        o_.resize(n);
        for (int i = 0; i < n; i++)
            o_[i] = i;
        int k_ = sp.temp <= 0 ? 1 : std::min(sp.top_k, n);
        std::partial_sort(o_.begin(), o_.begin() + k_, o_.end(), [&](int a, int b) { return vl[a] > vl[b] || (vl[a] == vl[b] && t[a] < t[b]); });
        if (sp.temp <= 0)
            return t[o_[0]];

        vector<double> pr(k_);
        double sum = 0;
        for (int i = 0; i < k_; i++)
            sum += pr[i] = std::exp((vl[o_[i]] - vl[o_[0]]) / sp.temp);
        while (k_ > 1 && pr[k_ - 1] < sp.min_p)
            sum -= pr[--k_];
        double acc = 0;
        int m = 0;
        while (m < k_) {
            acc += pr[m++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(pr.begin(), pr.begin() + m);
        return t[o_[dist(rng)]];
    }

    // as qfn::Model::sample, over this vocabulary
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k_ = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k_ <= 256) {
            k_ = g_glue.topk(lo, NV, k_, idx.data());
        } else {
            const int c = g_glue.above(lo, NV, -INFINITY, idx.data(), NV);
            k_ = std::min(k_, c);
            if (k_ == c)
                std::sort(idx.begin(), idx.begin() + c, better);
            else
                std::partial_sort(idx.begin(), idx.begin() + k_, idx.begin() + c, better);
        }

        vector<double> pr(k_);
        double sum = 0;
        for (int i = 0; i < k_; i++)
            sum += pr[i] = std::exp((lo[idx[i]] - lo[idx[0]]) / sp.temp);
        while (k_ > 1 && pr[k_ - 1] < sp.min_p)
            sum -= pr[--k_];
        double acc = 0;
        int n = 0;
        while (n < k_) {
            acc += pr[n++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(pr.begin(), pr.begin() + n);
        return idx[dist(rng)];
    }

    // ---- DSpark (RUNTIME.md 2.4): the context K and V of every row of every step, from mixes of the target features
    // (a rejected row's are overwritten before a block reads them); after sampling, a block of SBS rows after each
    // drafting segment's last kept token: 3 layers over their context and the block, the model's lm head, and the
    // Markov head's chain of drafts, one block position at a time

    InkKV spark_kv(int b) const {
        if (b == 1)   // every position: in the pages, after the global visits
            return { kvp, 0, npv(), nglob, kvt };
        return { (uint8_t*)sring + (size_t)(b / 2) * INK_RING * 2 * KVD * kv_bytes(kvt), sS, 0, 0, kvt };
    }

    void spark_seed(int T, cudaStream_t st) {
        const size_t S = (size_t)(TMAX + 2) * D;
        ink_mix(blk, NBLK, S, cur, fp(out_res_q), 1, sfeat + (SFT - 1) * S, S, InkNorm{ { fp(out_norm) }, eps }, T, st);
        InkMix mx{};
        for (int b = 0; b < SNB; b++) {
            mx.w[b] = fp(SB[b].mix);
            mx.n[b] = fp(SB[b].cnorm);
        }
        mx.w[SNB] = fp(s_mmix);
        mx.n[SNB] = fp(s_mnorm);
        ink_smix(sfeat, S, mx, SNB + 1, smx, S, eps, T, st);
        for (int b = 0; b < SNB; b++) {
            gemm(SB[b].kc, smx + b * S, skc, T, st);
            gemm(SB[b].vc, smx + b * S, svc, T, st, &SB[b].kc);
            ink_skv(skc, svc, fp(SB[b].kc_norm), eps, spark_kv(b), T, md, st);
        }
        ink_skeep(smx + SNB * S, sfr, T, md, st);
    }

    // dxn's rows through two or three projections sharing an activation format: one quantization, the GEMVs at once
    // (graph branches; up to 8 rows, the GEMV paths); else one after another
    void proj3(const Wt* a, float* ya, const Wt* b, float* yb, const Wt* c, float* yc, int n, cudaStream_t st) {
        const int f = cu_act(a->type);
        if (n > 8 || f < 0 || cu_act(b->type) != f || (c && cu_act(c->type) != f)) {
            gemm(*a, dxn, ya, n, st);
            gemm(*b, dxn, yb, n, st, a);
            if (c)
                gemm(*c, dxn, yc, n, st, b);
            return;
        }
        cu_quant(a->type, dxn, n, a->K, act);
        cu_mark(CU_FORK);
        gemm(*a, dxn, ya, n, st, nullptr, true);
        cu_mark(CU_BRANCH);
        gemm(*b, dxn, yb, n, st, nullptr, true);
        if (c) {
            cu_mark(CU_BRANCH);
            gemm(*c, dxn, yc, n, st, nullptr, true);
        }
        cu_mark(CU_JOIN);
    }

    // the nd blocks of the draft rows (smd, dx): their drafts and the softmax probability of each in ddid, dconf
    void spark_pass(int nd, cudaStream_t st) {
        const int n = nd * SBS;
        for (int b = 0; b < SNB; b++) {
            const SLayer& sl = SB[b];
            op_rms(dx, D, dxn, D, fp(sl.attn_norm), 1, n, D, eps, st);
            proj3(&sl.wq, dq, &sl.wk, dk, &sl.wv, dvv, n, st);
            ink_sqk(dq, dk, fp(sl.q_norm), fp(sl.k_norm), eps, n, smd, st);
            ink_sattn(dq, dk, dvv, spark_kv(b), b != 1, dao, nd, smd, dsp, st);
            gemm(sl.wo, dao, dxn, n, st);
            op_add(dx, dxn, (size_t)n * D, st);
            op_rms(dx, D, dxn, D, fp(sl.ffn_norm), 1, n, D, eps, st);
            proj3(&sl.gate, dg, &sl.up, du, nullptr, nullptr, n, st);
            op_silumul(du, dg, (size_t)n * SFF, st);
            gemm(sl.down, du, dxn, n, st);
            op_add(dx, dxn, (size_t)n * D, st);
        }
        op_rms(dx, D, dxn, D, fp(s_onorm), 1, n, D, eps, st);
        gemm(out, dxn + D, logits + NV, n - 1, st);   // (rows 1 .. n - 1: the first's logits go unread)
        // the Markov head's drafts among each row's candidates (at least the CAND_K best of its logits + b2): its W_2
        // rows for those only, not the whole vocabulary's (100 MB) at each of the 7 steps. A bf16 W_2; else all of it
        const bool cand = s_w2.type == fb::T_BF16;
        if (cand) {
            ink_sbias(logits, fp(s_b2), n, st);
            op_sample_cand(logits, n, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
        }
        for (int i = 1; i < SBS; i++) {
            ink_sjoint(dst, s_w1.p, ddid, i, dxn, sfr, djn, nd, smd, st);
            gemm(s_jw, djn, djo, nd, st);
            ink_sgate(djo, fp(s_jb), dst, dmk, i, nd, st);
            if (cand) {
                ink_spick(cval, cidx, ccnt, CCAP, s_w2.p, dmk, cap, i, ddid, dconf, nd, st);
                continue;
            }
            gemm(s_w2, dmk, dbias, nd, st);
            ink_scol(logits, dbias, fp(s_b2), cap, i, nd, st);
            op_argmax_rows(dbias, nd, NVU, nullptr, ddid + i * INK_NDM, st, dconf + i * INK_NDM, dscr);
        }
    }

    // the draft rows of the segments ds (each sampled; on the CPU, after sampling): a block after the segment's last
    // kept token s at positions s + 1 .. s + SBS, the first the token sampled after it (its embedding RMS-normed with
    // the drafter's norm), the others the mask rows; into hsm, hsx and hsdid
    void spark_plan(vector<Seg>& sg, const vector<int>& ds) {
        const Tensor& te = tc.model.get("token_embd.weight");
        Meta& M = *hsm;
        meta_init(M);
        int t = 0;
        for (int g = 0; g < (int)ds.size(); g++) {
            const Seg& sq = sg[ds[g]];
            const int kept = sq.draft >= 0 ? sq.acc : (int)sq.tok.size();
            const int s = sq.p0 + kept - 1, next = sq.draft >= 0 ? sq.outs.back() : sq.out;
            M.s0[g] = t;
            M.sn[g] = SBS;
            M.sslot[g] = sq.sq->slot;
            M.sbuf[g] = 0;
            M.ckpt[g] = -1;
            M.poff[g] = M.npages;
            std::copy(sq.sq->pages.begin(), sq.sq->pages.end(), M.page + M.npages);
            M.npages += (int)sq.sq->pages.size();
            hsdid[g] = next;
            for (int i = 0; i < SBS; i++, t++) {
                M.pos[t] = M.rp[t][0] = s + 1 + i;
                M.rp[t][1] = M.rp[t][2] = 0;
                M.slot[t] = sq.sq->slot;
                M.tseg[t] = g;
                float* r = hsx + (size_t)t * D;
                if (i) {
                    memcpy(r, s_mask.data() + (size_t)(i - 1) * D, D * 4);
                    continue;
                }
                deq(te.type, te.row(next), D, r);
                double ss = 0;
                for (int c = 0; c < D; c++)
                    ss += (double)r[c] * r[c];
                const float f = 1.f / sqrtf((float)(ss / D) + eps);
                for (int c = 0; c < D; c++)
                    r[c] *= f * s_anorm[c];
            }
        }

        M.T = t;
        M.nseg = (int)ds.size();
        M.nlog = 0;
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hX: a text token's embedding row, RMS-normed; an image row as it is
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        const float* nw = enorm.data();
        for (int i = t0; i < t1; i++) {
            float* row = hX + (size_t)i * D;
            if (img[i]) {
                memcpy(row, img[i], D * 4);
                continue;
            }
            deq(t.type, t.row(tok[i]), D, row);
            double ss = 0;
            for (int c = 0; c < D; c++)
                ss += (double)row[c] * row[c];
            const float s = 1.f / sqrtf((float)(ss / D) + eps);
            for (int c = 0; c < D; c++)
                row[c] *= s * nw[c];
        }
    }

    // ---- snapshots (rt/kvstore.h), in visit order so they restore under any split: a slot's convolution rings, then
    // its window rings (then DSpark's context rings and f_rnn rows); a page's K and V rows of every global visit (then
    // DSpark's)

    static int windows_before(int vv) {
        int n = 0;
        for (int u = 0; u < vv; u++)
            n += !global_layer(layer_of(u));
        return n;
    }

    template <class Stages> static size_t snap_state(Stages& st0, int slot, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t wb = (size_t)NWB * kv_bytes(st0[0]->kvt), cr = (size_t)NVIS * NRB * 4;
        if (ps)
            for (auto* m : st0) {
                ps->push_back({ m->g->device, (uint8_t*)(m->ring + slot * m->sR), m->sR * 4, h + (size_t)m->v0 * NRB * 4 });
                ps->push_back({ m->g->device, (uint8_t*)m->wkv + slot * m->nwin * wb, m->nwin * wb, h + cr + windows_before(m->v0) * wb });
            }
        size_t n = cr + windows_before(NVIS) * wb;
        for (auto* m : st0)
            if (m->sring) {
                const size_t a = m->sS * kv_bytes(m->kvt), b = (size_t)INK_NCR * D * 4;
                if (ps) {
                    ps->push_back({ m->g->device, (uint8_t*)m->sring + slot * a, a, h + n });
                    ps->push_back({ m->g->device, (uint8_t*)(m->sfr + (size_t)slot * INK_NCR * D), b, h + n + a });
                }
                n += a + b;
            }
        return n;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t kb = kv_bytes(st0[0]->kvt), vb = (size_t)NVB * kb;
        if (ps)
            for (auto* m : st0)
                ps->push_back({ m->g->device, (uint8_t*)m->kvp + (size_t)page * m->page_elems() * kb, m->npv() * vb,
                                h + (m->v0 - windows_before(m->v0)) * vb });
        return (NVIS - windows_before(NVIS) + st0.back()->spark()) * vb;
    }
};

// one wave: the stages in layer order
struct Pipe {
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;

    Model& at_visit(int vv) {
        for (Model* m : stages)
            if (vv < m->v1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    // One step of this wave: the embedding, each stage's visits (the carry over each boundary), the head, sampling;
    // with mtp, DSpark's drafts for its sampled segments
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
                const float* im = g.sq->erow(p0 + k);
                M.pos[T + k] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                M.rp[T + k][0] = p0 + k;
                M.rp[T + k][1] = im != nullptr;
                M.rp[T + k][2] = 0;
                img->push_back(im);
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
        if (after) {
            gate = add_job(s, stages[0]->cpu, K_ROUTE, -1);
            gate->prep = [](Job& j) { j.items = 0; };
            after->after(DONE, gate);
        }
        if (sig)   // no history beyond the positional state: nothing waits on it
            sig->signal(DONE + 1);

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
        Job* emb = cpun(K_EMBED, -1, nr, [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->cur, m0->hX, (size_t)T * D * 4);
        edge(emb, prev);

        const size_t S = (size_t)(TMAX + 2) * D;
        vector<Job*> fups;   // DSpark's features' uploads
        for (int vv = 0; vv < NVIS; vv++) {
            Model* m = &at_visit(vv);
            const int l = layer_of(vv);
            if (vv == m->v0 && vv > 0) {   // stage boundary: the stream and the blocks through this stage's pinned staging
                Model* src = &at_visit(vv - 1);
                for (int k = 0; k < SFT - 1 && m->spark(); k++)   // DSpark's features of earlier stages to the last
                    if (SFV[k] < vv) {
                        Model* fs = &at_visit(SFV[k]);
                        float* hf = m->hF + (size_t)k * TMAX * D;
                        Job* fd = copy(*fs, C_RESIDUAL, l, 2, hf, fs->sfeat + k * S, (size_t)T * D * 4);
                        edge(prev, fd);
                        Job* fu = copy(*m, C_RESIDUAL, l, 1, m->sfeat + k * S, hf, (size_t)T * D * 4);
                        edge(fd, fu);
                        fups.push_back(fu);
                    }
                const int nb = blocks_at(vv);
                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hX, src->cur, (size_t)T * D * 4);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, m->cur, m->hX, (size_t)T * D * 4);
                edge(down, up);
                prev = up;
                for (int b = 0; b < nb; b++) {
                    float* hb = m->hX + (size_t)(1 + b) * TMAX * D;
                    Job* bd = copy(*src, C_RESIDUAL, l, 2, hb, src->blk + b * S, (size_t)T * D * 4);
                    edge(down, bd);
                    Job* bu = copy(*m, C_RESIDUAL, l, 1, m->blk + b * S, hb, (size_t)T * D * 4);
                    edge(bd, bu);
                    edge(prev, bu);
                    prev = bu;
                }
                if (src == stages[0]) {
                    Job* p0 = add_job(s, stages[0]->cpu, K_PLAN, l);
                    p0->cpu = [s](Job&, int) {
                        s->past0 = true;
                        g_inbox.wake();
                    };
                    edge(down, p0);
                }
            }

            Job* vj;
            if (!after && !sig) {   // the stage's visits in one graph
                vj = gpu(*m, K_QSA, l, [m, T](cudaStream_t q) { m->run(Model::STAGE, T, q, [=](cudaStream_t sq) { m->visits(T, sq); }); });
                vj->aux = (uint32_t)m->l1;   // its layers end there (the UI's "layers l0-l1")
                vv = m->v1 - 1;
            } else {
                vj = gpu(*m, K_QSA, l, [m, vv, T](cudaStream_t q) { m->run(vv * 8, T, q, [=](cudaStream_t sq) { m->visit(vv, T, sq); }); });
            }
            enter(m, vj);
            edge(prev, vj);
            if (after)   // a prompt's next chunk: each visit after the chunk before's
                after->after(vv, vj);
            if (sig) {
                Job* t = add_job(s, stages[0]->cpu, K_ROUTE, l);
                t->prep = [sig, vv](Job& t) {
                    t.items = 0;
                    sig->signal(vv);
                };
                edge(vj, t);
            }
            m->xc->n_hit += (uint64_t)T * TOPK * (after || sig ? 1 : m->nvis());
            m->xc->n_all += (uint64_t)T * TOPK * (after || sig ? 1 : m->nvis());
            prev = vj;
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling; DSpark's context of the step's rows
        // beside them (every step: a sequence never loses drafting)
        Model* h = &last();
        if (h->hmind)
            prev = qfn::mind_rows(s, h, stages[0]->cpu, sg, tok, T, D, prev, [h](int a, int n, cudaStream_t q) { h->mind(a, n, q); },
                [h](float* x, int n) { memcpy(x, h->hmind, (size_t)n * D * 4); });
        Job* vis = prev;
        Job* sj = nullptr;
        auto seed = [&] {
            if (!h->spark())
                return;
            sj = gpu(*h, K_MTP, -1, [h, T](cudaStream_t q) { h->run(NVIS * 8 + 7, T, q, [=](cudaStream_t sq) { h->spark_seed(T, sq); }); });
            edge(vis, sj);
            for (Job* f : fups)
                edge(f, sj);
        };

        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);
        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog, cand](cudaStream_t q) {
                if (cand)
                    h->run(NVIS * 8 + 6, nlog, q, [=](cudaStream_t sq) { h->head_cand(nlog, sq); });
                else
                    h->run(NVIS * 8, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); });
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
            seed();
            if (!nsample)
                return s;

            prev = logits_d2h;
        } else {
            seed();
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
            auto ban = [&](const float* lo, int k) { return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out); };
            auto draw = [&](int k) { return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng); };
            if (g.draft >= 0) {   // DSpark's drafts after the first token, as dsf::Pipe::plan's: each kept while it comes out
                g.out = draw(0);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(draw(k));
                g.acc = (int)g.outs.size();
                for (int k = 1; k < (int)g.tok.size() && k <= g.acc && h->spark(); k++)   // each draft reached: whether it stood
                    h->cal.add(h->sraw[g.sq->slot][k], g.outs[k - 1] == g.tok[k]);
            } else {
                g.out = draw(g.nlog - 1);
            }
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);

        // DSpark: a block of drafts after each sampled segment's last kept token (up to INK_NDM segments whose blocks stay
        // inside the context); a segment's drafts are those whose chances' product (Calib) is mtp_min_p or more
        auto ds = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size() && sj && mtp; i++)
            if (sg[i].sample && sg[i].sq->mtp_ok && sg[i].p0 + (int)sg[i].tok.size() + SBS < qfn::CTX && (int)ds->size() < INK_NDM)
                ds->push_back(i);
        if (ds->empty())
            return s;

        const int nd = (int)ds->size();
        Job* sin = add_job(s, stages[0]->cpu, K_MTP, -1);
        sin->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_t0 = now_ns();
            h->spark_plan(*segs, *ds);
        };
        edge(smp, sin);
        Job* sup = add_job(s, h->g, K_COPY, -1, 1);
        sup->what = C_MTP;
        sup->aux = (uint32_t)(sizeof(Meta) + (size_t)nd * SBS * D * 4);
        sup->gpu = [h, nd](Job&, void* q) {
            const auto st = (cudaStream_t)q;
            CK(cudaMemcpyAsync(h->smd, h->hsm, meta_bytes(*h->hsm), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->dx, h->hsx, (size_t)nd * SBS * D * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(h->ddid, h->hsdid, INK_NDM * 4, cudaMemcpyHostToDevice, st));
        };
        edge(sin, sup);
        Job* sp = gpu(*h, K_MTP, -1, [h, nd](cudaStream_t q) { h->run(NVIS * 8 + 5, nd * SBS, q, [=](cudaStream_t sq) { h->spark_pass(nd, sq); }); });
        edge(sup, sp);
        edge(sj, sp);
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h](Job&, void* q) {
            CK(cudaMemcpyAsync(h->hsdid, h->ddid, SBS * INK_NDM * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->hsconf, h->dconf, SBS * INK_NDM * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };
        edge(sp, drafts);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);
        to_segs->cpu = [h, segs, ds, s](Job&, int) {
            s->mtp_ns = now_ns() - s->mtp_t0;
            for (int g = 0; g < (int)ds->size(); g++) {
                Seg& sq = (*segs)[(*ds)[g]];
                double stand = 1;
                sq.mdraft = -1;
                sq.mmore.clear();
                sq.mstand.clear();
                auto& raw = h->sraw[sq.sq->slot];
                for (int i = 1; i < SBS; i++)
                    raw[i] = h->hsconf[i * INK_NDM + g];
                for (int i = 1; i < SBS && (stand *= h->cal.at(raw[i])) >= qfn::mtp_min_p; i++) {
                    const int d = h->hsdid[i * INK_NDM + g];
                    if (i > 1)
                        sq.mmore.push_back(d);
                    else
                        sq.mdraft = d;
                    sq.mstand.push_back((float)stand);
                }
            }
        };
        edge(drafts, to_segs);
        return s;
    }
};

}   // namespace ink
