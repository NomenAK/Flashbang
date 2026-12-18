#pragma once
// Mistral 5 Nano's vision encoder (Mistral's Pixtral-style ViT, the vision GGUF of tool/m5n_pack.py, f16): an RMSNorm
// (ln_pre) over the 14 x 14 patches' embeddings, then 30 pre-norm blocks of 2048 (RMSNorm; 16 heads of 128 with a 2-D
// rotary embedding, no position embeddings; a SwiGLU of 6144), all patches of the image attending to each other; then
// an RMSNorm per patch, 2 x 2 patches merged (a linear layer of 4 x 2048 -> 2048) and the adapter (a GELU MLP to the text
// model's 3072). No biases. An image with sides of multiples of 28 (1540 at most) of wt x ht merged tokens is ([IMG] x wt
// [IMG_BREAK]) x ht in the prompt, the last [IMG_BREAK] an [IMG_END]: Task.emb holds that whole block, its [IMG_BREAK] and
// [IMG_END] rows the text model's embeddings of those tokens (in the GGUF), so the text model reads each of its positions
// in place of its tokens. Same interface as vis::Encoder (rt/vision.h); its kernels are rt/m5n_vision.cu's, with
// rt/flux.cu's attention.
#include "ops.h"
#include "flux_ops.h"
#include <thread>

// ---- f16 activations, f32 sums and residual; rows of 2048
// an RGB image (h x w x 3 bytes, sides multiples of 28) as f16 rows of 14 x 14 patches in merge order (the 2 x 2 blocks
// row-major, each block's patches row-major): [3][14][14] values (v / 255 - mean) / sd per channel, zeros to 608
void m5n_vis_patches(const uint8_t* img, int h, int w, const float* mean, const float* sd, void* out, cudaStream_t st);
// y (f16) = x / rms(x) * w
void m5n_vis_rms(const float* x, const float* w, void* y, int rows, float eps, cudaStream_t st);
// h = silu(g) u s of f16 rows [gate 6144 | up 6144] into rows of 6144
void m5n_vis_swiglu(const void* gu, void* h, int rows, float s, cudaStream_t st);
// n f16 values times s, in place
void m5n_vis_scale(void* p, size_t n, float s, cudaStream_t st);
// the 2-D rotary embedding of q's n rows, then k's n rows (f16, 16 heads of 128; n patches in merge order, px a row):
// pair (2i, 2i + 1) of a head turns by the patch's row times theta^(-2i / 64) for i < 32, by its column times
// theta^(-(2 (i - 32) + 1) / 64) after
void m5n_vis_rope(void* qk, int n, int px, float theta, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"

namespace m5n {

struct Vision {
    // CELL: a merged token's side; PK: a patch's 588 values padded
    static constexpr int PATCH = 14, CELL = 28, D = 2048, HEADS = 16, HD = 128, FF = 6144, PK = 608;
    // the SwiGLU's output is kept in f16 divided by FS, the down matrices times FS: its largest values (the last block's,
    // over 6e4 with some images) come near f16's limit
    static constexpr float FS = 64.f;
    int nout = 3072;   // the text model's width (the adapter's)
    int dev = 0;
    bool q8 = false;   // vision_q8: the matrices but the patch embedding as Q8_0 blocks (int8, an f16 scale per 32)
    int max_tok = 1024;   // the largest image, in merged tokens (sizes the workspace)
    int nl = 0;
    int side = 1540;   // an image's sides at most
    float eps = 1e-5f;
    float theta = 10000.f;
    static constexpr float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };   // the pixels' normalization (CLIP's)
    static constexpr float sd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
    fbr::Model m;

    struct Mat {   // [N][K]: f16, or with q8 int8 and its scales s (f16 [N][K / 32])
        void* w;
        void* s = nullptr;
    };

    struct Layer {
        Mat qkv[3], o, gu, down;   // gu: [gate | up]
        float *ln1, *ln2;
    };

    vector<Layer> L;
    void* pe;                 // the patch embedding, f16 [D][PK]
    float* pre;               // ln_pre
    float* mmn;               // the RMSNorm before the merge
    Mat mrg;                  // the 2 x 2 merge: [D][4 D], a patch's D columns after another's in merge order
    Mat w1, w2;               // the adapter
    float* zero;              // a zero bias (op_hgemm adds one)
    vector<float> brk, end;   // the [IMG_BREAK] and [IMG_END] rows

    // workspace for max_tok tokens (4 patches each); the merge and adapter reuse it (below)
    uint8_t* img;   // the image
    void* pt;       // patch rows
    float* X;       // the residual; at the end, the output rows (nout)
    void* Hn;       // a normed copy (D), the attention's output as f16
    void* QKV;      // q, k and v, n rows of D each; the merged rows (D)
    void* GU;       // [gate | up] (2 FF); the attention's output (f32)
    void* U;        // FF; the adapter's hidden rows (nout)

    // a request's image: nx = (w / 28 + 1) x (h / 28) tokens (ny 1) of a w x h image, each row of merged tokens and a break
    bool valid(int nx, int ny, int w, int h) const {
        const int wt = w / CELL, ht = h / CELL;
        return ny == 1 && w > 0 && h > 0 && w % CELL == 0 && h % CELL == 0 && w <= side && h <= side && wt * ht <= max_tok &&
               nx == (wt + 1) * ht;
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.hp.count("clip.vision.block_count"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        nout = (int)m.hpi("clip.vision.projection_dim");
        side = (int)m.hpi("clip.vision.image_size");
        theta = (float)m.hpf("clip.vision.rope_theta");
        return m.find("mm.img_break") != nullptr;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        auto mat = [&](size_t n, size_t k) {
            Mat m{ dv(n * k * (q8 ? 1 : 2), "vision weights") };
            if (q8)
                m.s = dv(n * k / 32 * 2, "vision weights");
            return m;
        };
        L.resize(nl);
        for (Layer& y : L) {
            for (Mat& m : y.qkv)
                m = mat(D, D);
            y.o = mat(D, D);
            y.gu = mat(2 * FF, D);
            y.down = mat(D, FF);
            y.ln1 = f(D, "vision weights");
            y.ln2 = f(D, "vision weights");
        }

        pe = h((size_t)D * PK, "vision weights");
        pre = f(D, "vision weights");
        mmn = f(D, "vision weights");
        mrg = mat(D, 4 * D);
        w1 = mat(nout, D);
        w2 = mat(nout, nout);
        zero = f(std::max(2 * FF, nout), "vision weights");
        const size_t n = (size_t)max_tok * 4, nt = max_tok;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * PK, "vision workspace");
        X = f(std::max(n * D, nt * nout), "vision workspace");
        Hn = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        GU = h(n * 2 * FF, "vision workspace");
        U = h(std::max(n * FF, nt * nout), "vision workspace");
    }

    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    vector<uint8_t> read(const string& name, size_t bytes) {
        const fbr::Tensor& t = m.get(name);
        vector<uint8_t> b(t.size);
        if (t.size != bytes || !t.read(0, t.size, b.data())) {
            fprintf(stderr, "%s: cannot read %zu bytes of %s\n", t.path.c_str(), bytes, name.c_str());
            exit(1);
        }

        return b;
    }

    // the buffers from space sp, the weights into them
    void place(Space* sp) {
        heap::Scope scope(heap::Vision);
        buffers([&](size_t n, const char* l) {
            uint8_t* p = sp->alloc(n, l);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", sp->name.c_str(), l);
                exit(1);
            }

            return p;
        });

        CK(cudaSetDevice(dev));
        auto up = [&](void* dst, const string& name, size_t n, size_t es) {   // n values of es bytes
            const vector<uint8_t> b(read(name, n * es));
            CK(cudaMemcpy(dst, b.data(), b.size(), cudaMemcpyHostToDevice));
        };
        // rows r0.. of m from n x k f16 values, times mul (a power of two)
        auto put = [&](const Mat& m, size_t r0, const uint16_t* h, size_t n, size_t k, float mul) {
            if (!q8) {
                CK(cudaMemcpy((uint16_t*)m.w + r0 * k, h, n * k * 2, cudaMemcpyHostToDevice));
                if (mul != 1)
                    m5n_vis_scale((uint16_t*)m.w + r0 * k, n * k, mul, 0);
                return;
            }

            vector<int8_t> q(n * k);
            vector<uint16_t> d(n * k / 32);
            vector<std::thread> th;
            const size_t nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            for (size_t t = 0; t < nt; t++)
                th.emplace_back([&, t] {
                    for (size_t b = t; b < d.size(); b += nt) {   // a block: its largest magnitude is 127 times its scale
                        float a = 0;
                        for (int i = 0; i < 32; i++)
                            a = std::max(a, fabsf(fbm::f16_soft(h[b * 32 + i])));
                        d[b] = fbm::f16_from_soft(a / 127 * mul);
                        const float ds = fbm::f16_soft(d[b]), id = ds ? mul / ds : 0;
                        for (int i = 0; i < 32; i++)
                            q[b * 32 + i] = (int8_t)std::clamp(lrintf(fbm::f16_soft(h[b * 32 + i]) * id), -127l, 127l);
                    }
                });
            for (std::thread& x : th)
                x.join();
            CK(cudaMemcpy((int8_t*)m.w + r0 * k, q.data(), q.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy((uint16_t*)m.s + r0 * k / 32, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
        };
        auto upm = [&](const Mat& m, size_t r0, const string& name, size_t n, size_t k, float mul = 1) {
            const vector<uint8_t> b(read(name, n * k * 2));
            put(m, r0, (const uint16_t*)b.data(), n, k, mul);
        };
        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            const char* qkv[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight" };
            for (int i = 0; i < 3; i++)
                upm(y.qkv[i], 0, b + qkv[i], D, D);
            upm(y.o, 0, b + "attn_out.weight", D, D);
            upm(y.gu, 0, b + "ffn_gate.weight", FF, D);
            upm(y.gu, FF, b + "ffn_up.weight", FF, D);
            upm(y.down, 0, b + "ffn_down.weight", D, FF, FS);
            up(y.ln1, b + "ln1.weight", D, 4);
            up(y.ln2, b + "ln2.weight", D, 4);
        }

        const int K = 3 * PATCH * PATCH;
        {   // the patch embedding (the convolution's [D][3][14][14]) zero padded to PK
            const vector<uint8_t> w(read("v.patch_embd.weight", (size_t)D * K * 2));
            vector<uint16_t> p((size_t)D * PK, 0);
            for (int r = 0; r < D; r++)
                memcpy(&p[(size_t)r * PK], &w[(size_t)r * K * 2], K * 2);
            CK(cudaMemcpy(pe, p.data(), p.size() * 2, cudaMemcpyHostToDevice));
        }

        {   // the merge ([D][D channels][2 x 2], F.unfold's order) as a matrix over 4 patches' rows: [D][2 x 2][D]
            const vector<uint8_t> w(read("mm.merge.weight", (size_t)D * 4 * D * 2));
            const uint16_t* a = (const uint16_t*)w.data();
            vector<uint16_t> r((size_t)D * 4 * D);
            for (size_t o = 0; o < D; o++)
                for (int c = 0; c < D; c++)
                    for (int k = 0; k < 4; k++)
                        r[(o * 4 + k) * D + c] = a[(o * D + c) * 4 + k];
            put(mrg, 0, r.data(), D, 4 * D, 1);
        }

        up(pre, "v.pre_ln.weight", D, 4);
        up(mmn, "v.mm_norm.weight", D, 4);
        upm(w1, 0, "mm.1.weight", nout, D);
        upm(w2, 0, "mm.2.weight", nout, nout);
        CK(cudaMemset(zero, 0, (size_t)std::max(2 * FF, nout) * 4));
        auto row = [&](const char* n) {
            const vector<uint8_t> b = read(n, (size_t)nout * 4);
            return vector<float>((const float*)b.data(), (const float*)b.data() + nout);
        };
        brk = row("mm.img_break");
        end = row("mm.img_end");
        CK(cudaDeviceSynchronize());
    }

    // the image's block of embeddings into t.emb, on stream st
    void encode(vis::Task& t, cudaStream_t st) {
        const int px = t.w / PATCH, n = px * (t.h / PATCH), wt = t.w / CELL, ht = t.h / CELL, T = wt * ht;
        uint16_t* q = (uint16_t*)QKV;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        m5n_vis_patches(img, t.h, t.w, mean, sd, pt, st);
        op_hgemm(pt, pe, zero, X, n, D, PK, 0, 0, st);
        op_rms(X, D, X, D, pre, 1, n, D, eps, st);
        for (Layer& y : L) {   // the residual adds in the GEMMs
            m5n_vis_rms(X, y.ln1, Hn, n, eps, st);
            for (int i = 0; i < 3; i++)
                op_hgemm(Hn, y.qkv[i].w, zero, q + (size_t)i * n * D, n, D, D, 2, 0, st, y.qkv[i].s);
            m5n_vis_rope(q, n, px, theta, st);
            op_attn128(q, q + (size_t)n * D, q + (size_t)2 * n * D, (float*)GU, 0, n, n, HEADS, HEADS, false, st);
            op_to_half((float*)GU, (uint16_t*)Hn, (size_t)n * D, 0, st);
            op_hgemm(Hn, y.o.w, zero, X, n, D, D, 1, 0, st, y.o.s);
            m5n_vis_rms(X, y.ln2, Hn, n, eps, st);
            op_hgemm(Hn, y.gu.w, zero, GU, n, 2 * FF, D, 2, 0, st, y.gu.s);
            m5n_vis_swiglu(GU, U, n, 1.f / FS, st);
            op_hgemm(U, y.down.w, zero, X, n, D, FF, 1, 0, st, y.down.s);
        }

        m5n_vis_rms(X, mmn, Hn, n, eps, st);
        op_hgemm(Hn, mrg.w, zero, QKV, T, D, 4 * D, 2, 0, st, mrg.s);   // 4 patches in merge order make one row of 4 D
        op_hgemm(QKV, w1.w, zero, U, T, nout, D, 3, 0, st, w1.s);      // GELU (tanh form)
        op_hgemm(U, w2.w, zero, X, T, nout, nout, 0, 0, st, w2.s);
        vector<float> rows((size_t)T * nout);
        CK(cudaMemcpyAsync(rows.data(), X, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        // the block: (wt rows, [IMG_BREAK]) x ht, the last break [IMG_END]
        t.nout = nout;
        t.emb.clear();
        t.emb.reserve((size_t)(wt + 1) * ht * nout);
        for (int r = 0; r < ht; r++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)r * wt * nout, rows.begin() + (size_t)(r + 1) * wt * nout);
            const vector<float>& e = r + 1 < ht ? brk : end;
            t.emb.insert(t.emb.end(), e.begin(), e.end());
        }
    }
};

}   // namespace m5n
#endif
