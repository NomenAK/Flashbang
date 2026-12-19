#pragma once
// Muse Glimmer 1.5's vision encoder (llama.cpp's muse-glimmer-1.5 projector: Meta's Perception Encoder ViT-G/14 and the
// model's adapter, from the mmproj GGUF; its matrices f16 here, or with vision_q8 Q8_0 blocks). An image with sides of
// multiples of 28 as 14 x 14 patches (the patch embedding's two temporal slabs summed: a still image is both frames), plus
// the learned 32 x 32 position embeddings resized bilinearly to the patch grid; a LayerNorm, then 50 pre-norm blocks of
// 1536 (LayerNorm; 16 heads of 96 with a 2-D rotary embedding, a head's first 48 dims turned by the patch's column + 1 and
// the rest by its row + 1; a GELU (erf) MLP of 8960; biases). Blocks 3, 7, .. 47 and 49 attend over the whole image, the
// others within windows of 32 x 32 patches (the patches run in window order: windows row-major, each one's patches
// row-major). A LayerNorm, each 2 x 2 patches as one row of 4 x 1536 (pixel shuffle: the config's out_hidden_size 6144)
// and the adapter: a GELU (erf) MLP 6144 -> 4096 -> 4096, then the projection to the text model's 6656. A w x h image is
// (w / 28) x (h / 28) rows in raster order, which the text model reads in place of its <|patch|> tokens (between
// <|image_start|> and <|image_end|>). Same interface as vis::Encoder (rt/vision.h); its kernels are rt/glimmer_vision.cu's.
#include "ops.h"

// ---- f16 activations, f32 sums and residual; rows of 1536
// an RGB image (sides multiples of 14, w wide) as f16 rows of 14 x 14 patches, row i patch perm[i] (raster index):
// [3][14][14] values v / 127.5 - 1, zeros to 592, then the same again (the patch embedding's hi | lo halves)
void gl_vis_patches(const uint8_t* img, int w, const int* perm, int n, void* out, cudaStream_t st);
// X row i += the position embedding of patch perm[i]: the 32 x 32 table resized bilinearly (half-pixel centers, as
// ggml_interpolate) to the py x px grid
void gl_vis_pos(const float* table, int py, int px, const int* perm, float* X, int n, cudaStream_t st);
// y = LayerNorm(x) w + b, f16 (or f32: may be x)
void gl_vis_ln(const float* x, const float* w, const float* b, void* y, bool f32, int rows, float eps, cudaStream_t st);
// the 2-D rotary embedding of the q and k heads in rows of q | k | v (f16): pair (2i, 2i + 1) of a head's first 48 dims
// turns by (x + 1) 10000^(-i / 24), of the rest by (y + 1) 10000^(-i / 24), for row i's patch perm[i] at (x, y)
void gl_vis_rope(void* qkv, const int* perm, int px, int n, cudaStream_t st);
// attention of every row over the rows of its window (win: each row's keys [start, end); null: all n), 16 heads of 96 in
// rows of q | k | v (f16 tensor cores), out rows of 1536 f16
void gl_vis_attn(const void* qkv, void* out, int n, const int* win, cudaStream_t st);
// the last LayerNorm of row i (patch perm[i] at (x, y)) into its 2 x 2 group's row of y: (y / 2) (px / 2) + x / 2, at
// 1536 ((y % 2) 2 + x % 2)
void gl_vis_merge(const float* x, const float* w, const float* b, const int* perm, int px, void* y, int n, float eps, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"
#include <thread>

namespace glimmer {

struct Vision {
    // PK: a patch's 588 values padded, twice; WIN: a window's side in patches
    static constexpr int PATCH = 14, CELL = 28, D = 1536, FF = 8960, PK = 1184, WIN = 32, SIDE = 32, MAXTOK = 4096;
    int nout = 6656;   // the text model's width (the projection's)
    int hid = 4096;    // the adapter's
    int dev = 0;
    int max_tok = 1024;     // the largest image, in tokens (sizes the workspace; 4096 at most, the model's)
    bool q8 = false;        // vision_q8: the matrices as Q8_0 blocks (int8, an f16 scale per 32) but the outlier blocks'
    vector<char> outlier;   // per block: its LayerNorms have outlier channels (blocks 0 and 1), whose huge inputs would
                            // magnify its weights' rounding (at 336 x 224: 21% off the f32 reference; these in f16: 8%)
    int nl = 0;
    float eps = 1e-5f;
    fbr::Model m;

    struct Mat {   // [N][K]: f16, or with q8 int8 and its scales s (f16 [N][K / 32])
        void* w;
        void* s = nullptr;
    };

    struct Layer {
        Mat qkv, o, up, down;   // qkv: [q | k | v]
        float *qkv_b, *o_b, *up_b, *down_b;
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    };

    vector<Layer> L;
    void* pe;                 // the patch embedding (the slabs' sum): f16 [D][hi 592 | lo 592]
    float* pos;               // the position embeddings, SIDE x SIDE rows
    float *pre_w, *pre_b;     // the LayerNorm before the blocks
    float *post_w, *post_b;   // and after them
    Mat mm0, mm1, mm2;        // the adapter; mm0's columns a patch's 1536 after another's (the file's: channel-major)
    float* zero;              // a zero bias (op_hgemm adds one)

    // workspace for max_tok tokens (4 patches each); the adapter reuses it (encode)
    uint8_t* img;   // the image
    int* idx;       // the patches' order (perm), then each row's window [start, end)
    void* pt;       // patch rows
    float* X;       // the residual; at the end, the output rows (nout)
    void* Hn;       // a normed copy, the attention's output; the merged rows (4 D)
    void* QKV;      // q | k | v; the adapter's second hidden rows
    void* U;        // the MLP's hidden rows; the adapter's first

    // a request's image: nx x ny tokens of a w x h image, sides multiples of 28
    bool valid(int nx, int ny, int w, int h) const { return nx > 0 && ny > 0 && nx * ny <= max_tok && w == nx * CELL && h == ny * CELL; }

    // the muse-glimmer-1.5 projector's tensors (manifests keep no strings: not its name): separate q, k and v, both temporal
    // slabs of the patch embedding and a 3-matrix adapter (Qwen3-VL's: attn_qkv, no mm.1)
    static bool mine(const fbr::Model& m) {
        return m.find("v.blk.0.attn_q.weight") && m.find("v.patch_embd.weight.1") && m.find("mm.1.weight");
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !mine(m))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        nout = (int)m.hpi("clip.vision.projection_dim");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        hid = (int)m.get("mm.0.weight").ne[1];
        max_tok = std::min(max_tok, MAXTOK);
        if (m.hpi("clip.vision.embedding_length") != D || m.hpi("clip.vision.feed_forward_length") != FF ||
            m.get("mm.0.weight").ne[0] != 4 * D || m.get("v.position_embd.weight").ne[1] != SIDE * SIDE)
            return false;

        outlier.assign(nl, 0);
        for (int l = 0; l < nl; l++)
            for (const char* n : { ".ln1.weight", ".ln2.weight" }) {   // a weight over 16 times their median magnitude
                vector<float> w = floats("v.blk." + to_string(l) + n, D);
                for (float& x : w)
                    x = fabsf(x);
                std::nth_element(w.begin(), w.begin() + D / 2, w.end());
                outlier[l] |= *std::max_element(w.begin(), w.end()) > 16 * w[D / 2];
            }

        return true;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        auto mat = [&](size_t n, size_t k, bool q) {
            Mat m{ dv(n * k * (q ? 1 : 2), "vision weights") };
            if (q)
                m.s = dv(n * k / 32 * 2, "vision weights");
            return m;
        };
        L.resize(nl);
        for (int l = 0; l < nl; l++) {
            Layer& y = L[l];
            const bool q = q8 && !outlier[l];
            y.qkv = mat(3 * D, D, q);
            y.o = mat(D, D, q);
            y.up = mat(FF, D, q);
            y.down = mat(D, FF, q);
            y.qkv_b = f(3 * D, "vision weights");
            y.o_b = f(D, "vision weights");
            y.up_b = f(FF, "vision weights");
            y.down_b = f(D, "vision weights");
            y.ln1_w = f(D, "vision weights");
            y.ln1_b = f(D, "vision weights");
            y.ln2_w = f(D, "vision weights");
            y.ln2_b = f(D, "vision weights");
        }

        pe = h((size_t)D * PK, "vision weights");
        pos = f((size_t)SIDE * SIDE * D, "vision weights");
        pre_w = f(D, "vision weights");
        pre_b = f(D, "vision weights");
        post_w = f(D, "vision weights");
        post_b = f(D, "vision weights");
        mm0 = mat(hid, 4 * D, q8);
        mm1 = mat(hid, hid, q8);
        mm2 = mat(nout, hid, q8);
        zero = f(std::max(FF, nout), "vision weights");
        const size_t n = (size_t)max_tok * 4, nt = max_tok;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        idx = (int*)dv(n * 3 * 4, "vision workspace");
        pt = h(n * PK, "vision workspace");
        X = f(std::max(n * D, nt * nout), "vision workspace");
        Hn = h(n * D, "vision workspace");
        QKV = h(std::max(n * 3 * D, nt * hid), "vision workspace");
        U = h(std::max(n * FF, nt * hid), "vision workspace");
    }

    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    // a tensor of n values (f32, f16 or bf16) as it is in the file
    vector<uint8_t> raw(const string& name, size_t n) {
        const fbr::Tensor& t = m.get(name);
        const size_t es = t.type == fb::T_F32 ? 4 : t.type == fb::T_F16 || t.type == fb::T_BF16 ? 2 : 0;
        vector<uint8_t> b(t.size);
        if (!es || t.size != n * es || !t.read(0, t.size, b.data())) {
            fprintf(stderr, "%s: cannot read %zu values of %s (f32, f16 or bf16)\n", t.path.c_str(), n, name.c_str());
            exit(1);
        }

        return b;
    }

    static float value(const uint8_t* b, size_t es, fb::Type ty, size_t i) {
        if (es == 4)
            return ((const float*)b)[i];

        const uint16_t h = ((const uint16_t*)b)[i];
        if (ty == fb::T_F16)
            return fbm::f16_soft(h);

        const uint32_t u = (uint32_t)h << 16;
        float v;
        memcpy(&v, &u, 4);
        return v;
    }

    vector<float> floats(const string& name, size_t n) {
        const vector<uint8_t> b = raw(name, n);
        const fb::Type ty = m.get(name).type;
        vector<float> v(n);
        for (size_t i = 0; i < n; i++)
            v[i] = value(b.data(), b.size() / n, ty, i);
        return v;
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
        // rows r0.. of m: n x k values b of tensor name's type (into Q8_0 blocks where m has scales)
        auto put = [&](const Mat& m, size_t r0, const string& name, const vector<uint8_t>& b, size_t n, size_t k) {
            const fb::Type ty = this->m.get(name).type;
            const size_t es = b.size() / (n * k);
            const bool q8 = m.s != nullptr;
            if (!q8 && es == 2) {   // f16 as it is, bf16 made f16 in place
                uint16_t* dst = (uint16_t*)m.w + r0 * k;
                CK(cudaMemcpy(dst, b.data(), b.size(), cudaMemcpyHostToDevice));
                if (ty == fb::T_BF16)
                    op_f16_from_bf16(dst, n * k, 0);
                return;
            }

            vector<int8_t> q(q8 ? n * k : 0);
            vector<uint16_t> d(q8 ? n * k / 32 : n * k);
            vector<std::thread> th;
            const size_t nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            for (size_t t = 0; t < nt; t++)
                th.emplace_back([&, t] {   // a range each (interleaved, the threads would share cache lines)
                    const size_t j0 = d.size() * t / nt, j1 = d.size() * (t + 1) / nt;
                    if (!q8) {   // f32 as f16
                        for (size_t i = j0; i < j1; i++)
                            d[i] = fbm::f16_from_soft(value(b.data(), es, ty, i));
                        return;
                    }

                    for (size_t j = j0; j < j1; j++) {   // a block: its largest magnitude is 127 times its scale
                        float v[32], a = 0;
                        for (int i = 0; i < 32; i++)
                            a = std::max(a, fabsf(v[i] = value(b.data(), es, ty, j * 32 + i)));
                        d[j] = fbm::f16_from_soft(a / 127);
                        const float ds = fbm::f16_soft(d[j]), id = ds ? 1 / ds : 0;
                        for (int i = 0; i < 32; i++) {   // rounded half away from zero (as ggml; MSVC's lrintf is slow)
                            const float x = v[i] * id;
                            q[j * 32 + i] = (int8_t)std::clamp((int)(x + (x < 0 ? -0.5f : 0.5f)), -127, 127);
                        }
                    }
                });
            for (std::thread& x : th)
                x.join();
            if (q8) {
                CK(cudaMemcpy((int8_t*)m.w + r0 * k, q.data(), q.size(), cudaMemcpyHostToDevice));
                CK(cudaMemcpy((uint16_t*)m.s + r0 * k / 32, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
            } else {
                CK(cudaMemcpy((uint16_t*)m.w + r0 * k, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
            }
        };
        auto upm = [&](const Mat& m, size_t r0, const string& name, size_t n, size_t k) { put(m, r0, name, raw(name, n * k), n, k); };
        auto upf = [&](float* dst, const string& name, size_t n) {
            const vector<float> v = floats(name, n);
            CK(cudaMemcpy(dst, v.data(), n * 4, cudaMemcpyHostToDevice));
        };
        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            const char* qkv[] = { "attn_q", "attn_k", "attn_v" };
            for (int i = 0; i < 3; i++) {
                upm(y.qkv, (size_t)i * D, b + qkv[i] + ".weight", D, D);
                upf(y.qkv_b + i * D, b + qkv[i] + ".bias", D);
            }
            upm(y.o, 0, b + "attn_out.weight", D, D);
            upm(y.up, 0, b + "ffn_up.weight", FF, D);
            upm(y.down, 0, b + "ffn_down.weight", D, FF);
            upf(y.o_b, b + "attn_out.bias", D);
            upf(y.up_b, b + "ffn_up.bias", FF);
            upf(y.down_b, b + "ffn_down.bias", D);
            upf(y.ln1_w, b + "ln1.weight", D);
            upf(y.ln1_b, b + "ln1.bias", D);
            upf(y.ln2_w, b + "ln2.weight", D);
            upf(y.ln2_b, b + "ln2.bias", D);
        }

        const int K = 3 * PATCH * PATCH;
        {   // the patch embedding ([D][3][14][14] each slab): the sum, split into f16 hi + lo
            const vector<float> a = floats("v.patch_embd.weight", (size_t)D * K), c = floats("v.patch_embd.weight.1", (size_t)D * K);
            vector<uint16_t> hl((size_t)D * PK, 0);
            for (size_t i = 0; i < (size_t)D * K; i++) {
                const float s = a[i] + c[i];
                const size_t r = i / K, j = i % K;
                hl[r * PK + j] = fbm::f16_from_soft(s);
                hl[r * PK + PK / 2 + j] = fbm::f16_from_soft(s - fbm::f16_soft(hl[r * PK + j]));
            }
            CK(cudaMemcpy(pe, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice));
        }

        {   // the adapter's first matrix: the file's column c * 4 + s (channel c of the group's patch s) to s * D + c
            vector<uint8_t> w = raw("mm.0.weight", (size_t)hid * 4 * D), r(w.size());
            const size_t es = w.size() / ((size_t)hid * 4 * D);
            for (size_t o = 0; o < (size_t)hid; o++)
                for (int c = 0; c < D; c++)
                    for (int s = 0; s < 4; s++)
                        memcpy(&r[((o * 4 + s) * D + c) * es], &w[(o * 4 * D + c * 4 + s) * es], es);
            put(mm0, 0, "mm.0.weight", r, hid, 4 * D);
        }

        upm(mm1, 0, "mm.1.weight", hid, hid);
        upm(mm2, 0, "mm.2.weight", nout, hid);
        upf(pos, "v.position_embd.weight", (size_t)SIDE * SIDE * D);
        upf(pre_w, "v.pre_ln.weight", D);
        upf(pre_b, "v.pre_ln.bias", D);
        upf(post_w, "v.post_ln.weight", D);
        upf(post_b, "v.post_ln.bias", D);
        CK(cudaMemset(zero, 0, (size_t)std::max(FF, nout) * 4));
        CK(cudaDeviceSynchronize());
    }

    // the image's rows into t.emb, on stream st
    void encode(vis::Task& t, cudaStream_t st) {
        const int px = t.w / PATCH, py = t.h / PATCH, n = px * py, T = n / 4;
        vector<int> h((size_t)3 * n);   // the patches in window order, then each one's window
        for (int wy = 0, k = 0; wy < py; wy += WIN)
            for (int wx = 0; wx < px; wx += WIN) {
                const int y1 = std::min(wy + WIN, py), x1 = std::min(wx + WIN, px), s = k, e = s + (y1 - wy) * (x1 - wx);
                for (int y = wy; y < y1; y++)
                    for (int x = wx; x < x1; x++) {
                        h[n + 2 * k] = s;
                        h[n + 2 * k + 1] = e;
                        h[k++] = y * px + x;
                    }
            }

        CK(cudaMemcpyAsync(idx, h.data(), h.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        gl_vis_patches(img, t.w, idx, n, pt, st);
        op_hgemm(pt, pe, zero, X, n, D, PK, 0, 0, st);
        gl_vis_pos(pos, py, px, idx, X, n, st);
        gl_vis_ln(X, pre_w, pre_b, X, true, n, eps, st);
        for (int l = 0; l < nl; l++) {   // the biases, GELU and the residual adds in the GEMMs
            Layer& y = L[l];
            gl_vis_ln(X, y.ln1_w, y.ln1_b, Hn, false, n, eps, st);
            op_hgemm(Hn, y.qkv.w, y.qkv_b, QKV, n, 3 * D, D, 2, 0, st, y.qkv.s);
            gl_vis_rope(QKV, idx, px, n, st);
            gl_vis_attn(QKV, Hn, n, l == nl - 1 || l % 4 == 3 ? nullptr : idx + n, st);
            op_hgemm(Hn, y.o.w, y.o_b, X, n, D, D, 1, 0, st, y.o.s);
            gl_vis_ln(X, y.ln2_w, y.ln2_b, Hn, false, n, eps, st);
            op_hgemm(Hn, y.up.w, y.up_b, U, n, FF, D, 5, 0, st, y.up.s);
            op_hgemm(U, y.down.w, y.down_b, X, n, D, FF, 1, 0, st, y.down.s);
        }

        gl_vis_merge(X, post_w, post_b, idx, px, Hn, n, eps, st);
        op_hgemm(Hn, mm0.w, zero, U, T, hid, 4 * D, 5, 0, st, mm0.s);
        op_hgemm(U, mm1.w, zero, QKV, T, hid, hid, 5, 0, st, mm1.s);
        op_hgemm(QKV, mm2.w, zero, X, T, nout, hid, 0, 0, st, mm2.s);
        t.nout = nout;
        t.emb.resize((size_t)T * nout);
        CK(cudaMemcpyAsync(t.emb.data(), X, t.emb.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

}   // namespace glimmer

namespace vis {

// a QFN or dense model's encoder: Qwen3-VL's, or Muse Glimmer's where the vision GGUF is its projector's
struct QwenOrGlimmer {
    int dev = 0;
    int max_tok = 1024;
    int nout = 0;
    bool q8 = false;   // vision_q8 (Glimmer's only)
    bool g = false;    // Glimmer's
    Encoder qw;
    glimmer::Vision gl;

    bool valid(int nx, int ny, int w, int h) const { return g ? gl.valid(nx, ny, w, h) : qw.valid(nx, ny, w, h); }

    bool load(const string& manifest, bool direct) {
        fbr::Model m;
        if (!m.load(manifest, false, direct))
            return false;

        g = glimmer::Vision::mine(m);
        gl.dev = qw.dev = dev;
        gl.max_tok = qw.max_tok = max_tok;
        gl.q8 = q8;
        if (!(g ? gl.load(manifest, direct) : qw.load(manifest, direct)))
            return false;

        nout = g ? gl.nout : qw.nout;
        max_tok = g ? gl.max_tok : qw.max_tok;
        return true;
    }

    size_t bytes() { return g ? gl.bytes() : qw.bytes(); }

    void place(Space* sp) { g ? gl.place(sp) : qw.place(sp); }

    void encode(Task& t, cudaStream_t st) { g ? gl.encode(t, st) : qw.encode(t, st); }
};

}   // namespace vis
#endif
