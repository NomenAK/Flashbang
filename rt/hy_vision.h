#pragma once
// Hy4.1 Flash's vision encoder (the vit.* tower, a SigLIP2-shaped ViT, and its rmsnorm_mlp_adapter; the vision GGUF of
// llama.cpp's conversion/hy_v4_flash.py): 16 x 16 patches embedded, a learned 128 x 128 position grid resampled to the
// image's patches (its only positions: the config's rope_2d settings are unused), 27 pre-norm blocks of 1152 (LayerNorm;
// 16 heads of 72, all patches attending to each other; a GELU MLP of 4304, erf form), then an RMSNorm, 2 x 2 patches
// merged (4 x 1152 -> 4608, GELU, -> the text model's 3072). An image with sides of multiples of 32 of wt x ht merged
// tokens is ht rows of wt + 1 pads in the prompt, between its start and end tokens: Task.emb holds them, each row's last
// v.image_newline. Same interface as vis::Encoder (rt/vision.h), whose kernels it runs, but the positions' (rt/hy_vision.cu).
#include "../src/std.h"
#include "ops.h"

// X += the position embeddings (a side x side grid of rows of n) resampled to the py x px patch grid, in merge order:
// bilinear at (i + 0.5) side / (p + 0.1) - 0.5, clamped to the grid
void hy_vis_pos(const float* table, int side, int py, int px, float* X, int n, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"

namespace hy {

struct Vision {
    // CELL: a merged token's side; FFP: the MLP's width padded to whole 64-row tiles (zero rows and columns)
    static constexpr int PATCH = 16, CELL = 32, D = 1152, HEADS = 16, HD = 72, FF = 4304, FFP = 4352;
    int nout = 3072;      // the text model's width (the projection's)
    int dev = 0;
    int max_tok = 1024;   // the largest image, in merged tokens (sizes the workspace)
    int nl = 0;
    int side = 128;       // the position grid's
    float eps = 1e-5f;
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *up, *down;   // f16 [N][K]
        float *qkv_b, *o_b, *up_b, *down_b;
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    };

    vector<Layer> L;
    void* pe;   // the patch embedding, [D][hi 768 | lo 768] f16
    float* pe_b;
    float* pos;
    float* mmn;        // the RMSNorm before the merge
    void *mm0, *mm2;   // the merge ([4 D][4 D], a patch's D columns after another's in merge order), the projection
    float *mm0_b, *mm2_b;
    vector<float> newline;

    // workspace for max_tok tokens (4 patches each)
    uint8_t* img;   // the image
    void* pt;       // patch rows (2 x 768)
    float* X;       // the residual (D)
    void *Hn, *A;   // a normed copy, the attention output (D)
    void* QKV;      // 3 D
    void* U;        // FFP; the merged rows (4 D)
    float* Y;       // the output (nout)

    // a request's image: nx = w / 32 + 1 (its newline column) by ny = h / 32 tokens of a w x h image
    bool valid(int nx, int ny, int w, int h) const {
        return w > 0 && h > 0 && w == (nx - 1) * CELL && h == ny * CELL && (nx - 1) * ny <= max_tok;
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.find("v.image_newline"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        nout = (int)m.hpi("clip.vision.projection_dim");
        side = (int)m.hpi("clip.vision.image_size") / PATCH;
        return true;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        L.resize(nl);
        for (Layer& y : L) {
            y.qkv = h((size_t)3 * D * D, "vision weights");
            y.o = h((size_t)D * D, "vision weights");
            y.up = h((size_t)FFP * D, "vision weights");
            y.down = h((size_t)D * FFP, "vision weights");
            y.qkv_b = f(3 * D, "vision weights");
            y.o_b = f(D, "vision weights");
            y.up_b = f(FFP, "vision weights");
            y.down_b = f(D, "vision weights");
            y.ln1_w = f(D, "vision weights");
            y.ln1_b = f(D, "vision weights");
            y.ln2_w = f(D, "vision weights");
            y.ln2_b = f(D, "vision weights");
        }

        pe = h((size_t)D * 1536, "vision weights");
        pe_b = f(D, "vision weights");
        pos = f((size_t)side * side * D, "vision weights");
        mmn = f(D, "vision weights");
        mm0 = h((size_t)16 * D * D, "vision weights");
        mm0_b = f(4 * D, "vision weights");
        mm2 = h((size_t)nout * 4 * D, "vision weights");
        mm2_b = f(nout, "vision weights");
        const size_t n = (size_t)max_tok * 4;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * 1536, "vision workspace");
        X = f(n * D, "vision workspace");
        Hn = h(n * D, "vision workspace");
        A = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        U = h(n * FFP, "vision workspace");
        Y = f((size_t)max_tok * nout, "vision workspace");
    }

    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    // a tensor of n values, whatever its float type, as f32
    vector<float> read(const string& name, size_t n) {
        const fbr::Tensor& t = m.get(name);
        const size_t es = t.type == fb::T_F32 ? 4 : 2;
        vector<uint8_t> b(t.size);
        if (t.size != n * es || !t.read(0, t.size, b.data())) {
            fprintf(stderr, "%s: cannot read %zu values of %s\n", t.path.c_str(), n, name.c_str());
            exit(1);
        }

        vector<float> v(n);
        if (es == 4)
            memcpy(v.data(), b.data(), b.size());
        const uint16_t* h = (const uint16_t*)b.data();
        for (size_t i = 0; es == 2 && i < n; i++) {
            const uint32_t u = (uint32_t)h[i] << 16;
            if (t.type == fb::T_BF16)
                memcpy(&v[i], &u, 4);
            else
                v[i] = fbm::f16_soft(h[i]);
        }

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
        auto upf = [&](float* dst, const vector<float>& v) { CK(cudaMemcpy(dst, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); };
        // n x k values as f16 rows of kp, zeros past k
        auto put = [&](void* dst, const vector<float>& v, size_t n, size_t k, size_t kp) {
            vector<uint16_t> h(n * kp, 0);
            for (size_t r = 0; r < n; r++)
                for (size_t c = 0; c < k; c++)
                    h[r * kp + c] = fbm::f16_from_soft(v[r * k + c]);
            CK(cudaMemcpy(dst, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        };

        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            const char* qkv[] = { "attn_q", "attn_k", "attn_v" };
            for (int i = 0; i < 3; i++) {
                put((uint16_t*)y.qkv + (size_t)i * D * D, read(b + qkv[i] + ".weight", (size_t)D * D), D, D, D);
                upf(y.qkv_b + i * D, read(b + qkv[i] + ".bias", D));
            }

            put(y.o, read(b + "attn_out.weight", (size_t)D * D), D, D, D);
            upf(y.o_b, read(b + "attn_out.bias", D));
            CK(cudaMemset(y.up, 0, (size_t)FFP * D * 2));
            CK(cudaMemset(y.up_b, 0, FFP * 4));
            put(y.up, read(b + "ffn_up.weight", (size_t)FF * D), FF, D, D);
            upf(y.up_b, read(b + "ffn_up.bias", FF));
            put(y.down, read(b + "ffn_down.weight", (size_t)D * FF), D, FF, FFP);
            upf(y.down_b, read(b + "ffn_down.bias", D));
            upf(y.ln1_w, read(b + "ln1.weight", D));
            upf(y.ln1_b, read(b + "ln1.bias", D));
            upf(y.ln2_w, read(b + "ln2.weight", D));
            upf(y.ln2_b, read(b + "ln2.bias", D));
        }

        {   // split into f16 hi + lo (op_vis_patches writes each patch twice)
            const vector<float> w(read("v.patch_embd.weight", (size_t)D * 768));
            vector<float> hl((size_t)D * 1536);
            for (size_t i = 0; i < w.size(); i++) {
                const float hi = fbm::f16_soft(fbm::f16_from_soft(w[i]));
                hl[i / 768 * 1536 + i % 768] = hi;
                hl[i / 768 * 1536 + 768 + i % 768] = w[i] - hi;
            }

            put(pe, hl, D, 1536, 1536);
        }

        {   // the merge, a 2 x 2 convolution ([4 D][D][2 x 2]), as a matrix over 4 patches' rows: [4 D][2 x 2][D]
            const vector<float> w(read("mm.0.weight", (size_t)16 * D * D));
            vector<float> r(w.size());
            for (size_t o = 0; o < 4 * D; o++)
                for (size_t c = 0; c < D; c++)
                    for (size_t k = 0; k < 4; k++)
                        r[(o * 4 + k) * D + c] = w[(o * D + c) * 4 + k];
            put(mm0, r, 4 * D, 4 * D, 4 * D);
        }

        upf(pe_b, read("v.patch_embd.bias", D));
        upf(pos, read("v.position_embd.weight", (size_t)side * side * D));
        upf(mmn, read("mm.pre_norm.weight", D));
        upf(mm0_b, read("mm.0.bias", 4 * D));
        put(mm2, read("mm.2.weight", (size_t)nout * 4 * D), nout, 4 * D, 4 * D);
        upf(mm2_b, read("mm.2.bias", nout));
        newline = read("v.image_newline", nout);
        CK(cudaDeviceSynchronize());
    }

    // the image's rows of embeddings and newlines into t.emb, on stream st
    void encode(vis::Task& t, cudaStream_t st) {
        const int py = t.h / PATCH, px = t.w / PATCH, n = py * px, wt = px / 2, ht = py / 2, T = wt * ht;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        op_vis_patches(img, t.h, t.w, pt, st);   // in merge order, which only the positions and the merge see
        op_hgemm(pt, pe, pe_b, X, n, D, 1536, 0, 0, st);
        hy_vis_pos(pos, side, py, px, X, D, st);
        for (Layer& y : L) {   // the biases, GELU and the residual adds in the GEMMs
            op_layernorm(X, Hn, y.ln1_w, y.ln1_b, n, D, eps, st);
            op_hgemm(Hn, y.qkv, y.qkv_b, QKV, n, 3 * D, D, 2, 0, st);
            op_vis_attn(QKV, A, n, HEADS, HD, st);
            op_hgemm(A, y.o, y.o_b, X, n, D, D, 1, 0, st);
            op_layernorm(X, Hn, y.ln2_w, y.ln2_b, n, D, eps, st);
            op_hgemm(Hn, y.up, y.up_b, U, n, FFP, D, 5, 0, st);
            op_hgemm(U, y.down, y.down_b, X, n, D, FFP, 1, 0, st);
        }

        op_rms(X, D, X, D, mmn, 1, n, D, eps, st);
        op_to_half(X, (uint16_t*)Hn, (size_t)n * D, 0, st);
        op_hgemm(Hn, mm0, mm0_b, U, T, 4 * D, 4 * D, 5, 0, st);   // 4 patches in merge order make one row of 4 D
        op_hgemm(U, mm2, mm2_b, Y, T, nout, 4 * D, 0, 0, st);
        vector<float> rows((size_t)T * nout);
        CK(cudaMemcpyAsync(rows.data(), Y, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        t.nout = nout;
        t.emb.clear();
        t.emb.reserve((size_t)(wt + 1) * ht * nout);
        for (int r = 0; r < ht; r++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)r * wt * nout, rows.begin() + (size_t)(r + 1) * wt * nout);
            t.emb.insert(t.emb.end(), newline.begin(), newline.end());
        }
    }
};

}   // namespace hy
#endif
