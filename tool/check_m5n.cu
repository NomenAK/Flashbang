// Standalone GPU checks of Mistral 5 Nano's ops (rt/m5n.cu) against straightforward host versions of rt/m5n_ops.h's
// semantics, on random inputs. Errors are the largest absolute difference, and that over the largest reference value.
#include "../rt/m5n_ops.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        auto e = (x);                                                                                                                      \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

constexpr int D = 3072, DR = 3 * D, GH = 24, GK = 128, GV = 64, GN = 3, AH = 16, AD = 256, IH = 4, ID = 128, NSEL = 2048;
constexpr int NE = 512, MK = 10, DL = 768;
int failures = 0;
std::mt19937 rng(1);

double nrm(double s = 1) {
    return std::normal_distribution<double>(0, s)(rng);
}
double uni(double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(rng);
}
vector<float> randn(size_t n, double s = 1) {
    vector<float> v(n);
    for (auto& x : v)
        x = (float)nrm(s);
    return v;
}
vector<float> randu(size_t n, double a, double b) {
    vector<float> v(n);
    for (auto& x : v)
        x = (float)uni(a, b);
    return v;
}

template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
template <class T> T* up(const vector<T>& v) {
    T* p = alloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> vector<T> down(const T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class... P> void free_all(P*... p) {
    for (void* q : { (void*)p... })
        CK(cudaFree(q));
}

struct Err {
    double abs = 0, ref = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::isnan(got) ? INFINITY : fabs(got - want));
        ref = std::max(ref, fabs(want));
    }
    double rel() const { return abs / std::max(ref, 1e-30); }
};

// tol on the error over the largest reference value
void result(const char* name, const Err& e, double tol) {
    const bool ok = e.rel() <= tol;
    printf("%-44s max abs %.3e  rel %.3e  (tol %.0e) %s\n", name, e.abs, e.rel(), tol, ok ? "ok" : "FAIL");
    failures += !ok;
}
void count(const char* name, long bad, long of) {
    printf("%-44s %ld of %ld differ %s\n", name, bad, of, bad ? "FAIL" : "ok");
    failures += bad != 0;
}

double sig(double x) {
    return 1 / (1 + exp(-x));
}

// element formats (0 / KV_F32 f32, 1 / KV_F16 f16, 2 / KV_BF16 bf16, 3 / KV_E4M3 e4m3) on the host
uint8_t h_f_e4m3(float f) {
    uint32_t fb;
    memcpy(&fb, &f, 4);
    const uint32_t s = fb >> 24 & 0x80;
    const float a = std::min(fabsf(f), 448.f);
    if (a < 0.015625f)
        return (uint8_t)(s | (uint32_t)std::lrint((double)a * 512.0));
    uint32_t u;
    memcpy(&u, &a, 4);
    u += 0x7ffff + (u >> 20 & 1);
    return (uint8_t)(s | ((u >> 23) - 120) << 3 | (u >> 20 & 7));
}
// same E4M3 decode as src/simd.h's e4m3() (standalone nvcc check does not include src/simd.h)
float h_e4m3_f(uint32_t b) {
    const int e = (int)(b >> 3 & 15), m = (int)(b & 7);
    const float v = e ? ldexpf((float)(8 + m), e - 10) : ldexpf((float)m, -9);
    return b & 0x80 ? -v : v;
}
int fbytes(int f) {
    return f == KV_F32 ? 4 : f == KV_E4M3 ? 1 : 2;
}
void fput(void* p, size_t i, int f, float v) {
    if (f == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (f == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else if (f == KV_E4M3)
        ((uint8_t*)p)[i] = h_f_e4m3(v);
    else
        ((float*)p)[i] = v;
}
float fget(const void* p, size_t i, int f) {
    return f == KV_F16    ? __half2float(((const __half*)p)[i])
           : f == KV_BF16 ? __bfloat162float(((const __nv_bfloat16*)p)[i])
           : f == KV_E4M3 ? h_e4m3_f(((const uint8_t*)p)[i])
                          : ((const float*)p)[i];
}
float fround(float v, int f) {
    char b[4];
    fput(b, 0, f, v);
    return fget(b, 0, f);
}

// ---- the wide residual, the gate norm, layer norm

void residual() {
    const int T = 5;
    const float eps = 1e-5f;
    auto R = randn((size_t)T * DR), lg = randu(3, -3, 3), w = randu(D, .4, 2.3), y = randn((size_t)T * D), y2 = randn((size_t)T * D);
    auto wl = randu(3, -6, 2), rl = randu(3, -2, 5);
    float *dR = up(R), *dlg = up(lg), *dw = up(w), *dy = up(y), *dy2 = up(y2), *dwl = up(wl), *drl = up(rl), *dout = alloc<float>(T * D);
    m5n_read(dR, dlg, dw, eps, dout, T, 0);
    auto out = down(dout, (size_t)T * D);
    Err e;
    for (int t = 0; t < T; t++) {
        vector<double> m(D);
        double ss = 0;
        for (int i = 0; i < D; i++) {
            for (int s = 0; s < 3; s++)
                m[i] += sig(lg[s]) * R[(size_t)t * DR + s * D + i];
            ss += m[i] * m[i];
        }
        const double rs = 1 / sqrt(ss / D + eps);
        for (int i = 0; i < D; i++)
            e.add(out[(size_t)t * D + i], m[i] * rs * w[i]);
    }
    result("m5n_read", e, 1e-5);

    const vector<int> idx = { 3, 0, 4 };   // the MTP's rows: m5n_read of R's rows by index
    int* didx = up(idx);
    m5n_read_rows(dR, didx, dlg, dw, eps, dout, (int)idx.size(), 0);
    auto rows = down(dout, idx.size() * D);
    long bad = 0;
    for (size_t r = 0; r < idx.size(); r++)
        for (int i = 0; i < D; i++)
            bad += rows[r * D + i] != out[(size_t)idx[r] * D + i];
    count("m5n_read_rows", bad, (long)(idx.size() * D));

    const int NV = 7;   // the chain's draft embeddings: Q8_0 rows (an f16 scale, 32 int8 a block) by id
    vector<uint8_t> tab((size_t)NV * D / 32 * 34);
    for (size_t b = 0; b < tab.size() / 34; b++) {
        *(__half*)&tab[b * 34] = __float2half((float)uni(.001, .02));
        for (int k = 0; k < 32; k++)
            tab[b * 34 + 2 + k] = (uint8_t)(int8_t)std::uniform_int_distribution<int>(-127, 127)(rng);
    }
    const vector<int> ids = { 6, 2, 2, 0 };
    uint8_t* dtab = up(tab);
    int* dids = up(ids);
    float* demb = alloc<float>(ids.size() * D);
    m5n_embed_q8(dtab, dids, (int)ids.size(), demb, 0);
    auto emb = down(demb, ids.size() * D);
    Err ee;
    for (size_t r = 0; r < ids.size(); r++)
        for (int i = 0; i < D; i++) {
            const uint8_t* b = &tab[((size_t)ids[r] * D + i) / 32 * 34];
            ee.add(emb[r * D + i], (double)__half2float(*(const __half*)b) * (int8_t)b[2 + i % 32]);
        }
    result("m5n_embed_q8", ee, 1e-6);

    for (int with2 = 0; with2 < 2; with2++) {
        CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
        m5n_write(dR, dy, with2 ? dy2 : nullptr, dwl, drl, T, 0);
        auto R1 = down(dR, R.size());
        Err ew;
        for (int t = 0; t < T; t++)
            for (int s = 0; s < 3; s++)
                for (int i = 0; i < D; i++) {
                    const size_t x = (size_t)t * DR + s * D + i;
                    const double u = y[(size_t)t * D + i] + (with2 ? y2[(size_t)t * D + i] : 0.);
                    ew.add(R1[x], R[x] * (1 - .1 * sig(-rl[s])) + 2 * sig(wl[s]) * u);
                }
        result(with2 ? "m5n_write (y + y2)" : "m5n_write (y)", ew, 1e-6);
    }
}

void gate_norm() {
    const int T = 7;
    const float eps = 1e-5f;
    auto o = randn((size_t)T * GH * GV), z = randn((size_t)T * GH * GV, 2), w = randu(GH * GV, .4, 2.3);
    float *dO = up(o), *dz = up(z), *dw = up(w), *dy = alloc<float>(o.size());
    for (int inplace = 0; inplace < 2; inplace++) {
        m5n_gate_norm(dO, dz, dw, eps, inplace ? dO : dy, T, 0);
        auto y = down(inplace ? dO : dy, o.size());
        Err e;
        for (int r = 0; r < T * GH; r++) {
            double x[GV], ss = 0;
            for (int i = 0; i < GV; i++) {
                const double zz = z[(size_t)r * GV + i];
                x[i] = o[(size_t)r * GV + i] * zz * sig(zz);
                ss += x[i] * x[i];
            }
            const double rs = 1 / sqrt(ss / GV + eps);
            for (int i = 0; i < GV; i++)
                e.add(y[(size_t)r * GV + i], x[i] * rs * w[r % GH * GV + i]);
        }
        result(inplace ? "m5n_gate_norm (in place)" : "m5n_gate_norm", e, 1e-5);
    }
}

void layernorm() {
    for (int n : { 128, 3072 }) {
        const int rows = n == 128 ? 9 : 3;
        const float eps = 1e-6f;
        auto x = randn((size_t)rows * n, 2), w = randu(n, .5, 1.5), b = randn(n, .3);
        for (auto& v : x)
            v += 3;
        float *dx = up(x), *dw = up(w), *db = up(b), *dy = alloc<float>(x.size());
        for (int inplace = 0; inplace < 2; inplace++) {
            if (inplace)
                CK(cudaMemcpy(dy, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            m5n_layernorm(inplace ? dy : dx, dw, db, dy, rows, n, eps, 0);
            auto y = down(dy, x.size());
            Err e;
            for (int r = 0; r < rows; r++) {
                double mean = 0, var = 0;
                for (int i = 0; i < n; i++)
                    mean += x[(size_t)r * n + i] / n;
                for (int i = 0; i < n; i++)
                    var += (x[(size_t)r * n + i] - mean) * (x[(size_t)r * n + i] - mean) / n;
                for (int i = 0; i < n; i++)
                    e.add(y[(size_t)r * n + i], (x[(size_t)r * n + i] - mean) / sqrt(var + eps) * w[i] + b[i]);
            }
            char name[64];
            snprintf(name, sizeof(name), "m5n_layernorm n %d%s", n, inplace ? " (in place)" : "");
            result(name, e, 1e-5);
        }
    }
}

// ---- gated delta product: segments of different lengths over 5 slots, two of them MTP chains of 4 buffers, one with 2;
// three segments with checkpoints

void gdp() {
    struct Seg {
        int slot, n, sbuf, ckpt;
    };
    const Seg sg[] = { { 0, 4, 2, 0 }, { 2, 2, 1, 0 }, { 4, 37, 0, -1 }, { 1, 3, 0, 1 }, { 3, 1, 0, -1 } };
    const int nseg = 5, nslot = 5, n2 = 3, nc = 2, nb = 4;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    meta_init(m);
    m.n2 = n2, m.nc = nc, m.nb = nb, m.nseg = nseg, m.T = 0;
    for (int s = 0; s < nseg; s++) {
        m.s0[s] = m.T, m.sn[s] = sg[s].n, m.sslot[s] = sg[s].slot, m.sbuf[s] = sg[s].sbuf, m.ckpt[s] = sg[s].ckpt, m.poff[s] = 0;
        for (int i = 0; i < sg[s].n; i++, m.T++)
            m.pos[m.T] = 100 + i, m.slot[m.T] = sg[s].slot, m.tseg[m.T] = s;
    }
    const int T = m.T, nbuf = (int)sbuf_first(nslot, n2, nc, nb);
    const size_t SS = (size_t)GH * GK * GV, stride = SS + 32;

    auto unit = [](vector<float>& x, int hd) {
        for (size_t r = 0; r < x.size() / hd; r++) {
            double ss = 0;
            for (int i = 0; i < hd; i++)
                ss += (double)x[r * hd + i] * x[r * hd + i];
            for (int i = 0; i < hd; i++)
                x[r * hd + i] = (float)(x[r * hd + i] / sqrt(ss));
        }
    };
    auto q = randn((size_t)T * GH * GK), k = randn((size_t)T * GH * GN * GK), v = randn((size_t)T * GH * GN * GV);
    auto a = randn((size_t)T * GH, 1.5), b = randn((size_t)T * GH * GN, 1.5), A_log = randu(GH, -2, 1), dtb = randu(GH, -1, 1);
    unit(q, GK);
    unit(k, GK);
    for (int i = 0; i < 12; i++)
        a[(size_t)rng() % a.size()] = 25;   // softplus's linear range
    float *dq = up(q), *dk = up(k), *dv = up(v), *da = up(a), *db = up(b), *dA = up(A_log), *ddt = up(dtb), *dy = alloc<float>((size_t)T * GH * GV);
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
    auto S0 = randn(nbuf * stride, .3);

    for (int f = 0; f < 3; f++) {
        vector<uint8_t> hs(nbuf * stride * fbytes(f));
        for (size_t i = 0; i < nbuf * stride; i++)
            fput(hs.data(), i, f, S0[i]);
        void* dS = up(hs);
        m5n_gdp(dq, dk, dv, da, db, dA, ddt, dS, f, stride, dy, T, dm, 0);
        CK(cudaDeviceSynchronize());
        auto y = down(dy, (size_t)T * GH * GV);
        auto hs1 = down((uint8_t*)dS, hs.size());

        // the reference: the buffers as they should be after the step (untouched ones as they were)
        vector<double> want(nbuf * stride);
        vector<char> exact(nbuf * stride, 1);
        for (size_t i = 0; i < want.size(); i++)
            want[i] = fget(hs.data(), i, f);
        Err ey, es;
        for (int s = 0; s < nseg; s++) {
            const int slot = sg[s].slot, cnt = sbuf_count(slot, n2, nc, nb);
            const size_t first = sbuf_first(slot, n2, nc, nb);
            auto buf = [&](int ahead) { return (first + (sg[s].sbuf + ahead) % cnt) * stride; };
            vector<double> St(SS);
            for (size_t i = 0; i < SS; i++)
                St[i] = want[buf(0) + i];
            for (int t = m.s0[s]; t < m.s0[s] + m.sn[s]; t++) {
                for (int h = 0; h < GH; h++) {
                    double* M = &St[(size_t)h * GK * GV];   // [k][v]
                    const double xa = a[(size_t)t * GH + h] + dtb[h], sp = xa > 20 ? xa : log1p(exp(xa));
                    const double decay = exp(-exp((double)A_log[h]) * sp);
                    for (int x = 0; x < GN; x++) {
                        const float* kk = &k[(((size_t)t * GH + h) * GN + x) * GK];
                        const float* vv = &v[(((size_t)t * GH + h) * GN + x) * GV];
                        const double beta = sig(b[((size_t)t * GH + h) * GN + x]);
                        if (!x)
                            for (int i = 0; i < GK * GV; i++)
                                M[i] *= decay;
                        for (int j = 0; j < GV; j++) {
                            double mem = 0;
                            for (int i = 0; i < GK; i++)
                                mem += M[i * GV + j] * kk[i];
                            const double e = beta * (vv[j] - mem);
                            for (int i = 0; i < GK; i++)
                                M[i * GV + j] += kk[i] * e;
                        }
                    }
                    for (int j = 0; j < GV; j++) {
                        double o = 0;
                        for (int i = 0; i < GK; i++)
                            o += M[i * GV + j] * q[((size_t)t * GH + h) * GK + i];
                        ey.add(y[((size_t)t * GH + h) * GV + j], o / sqrt((double)GK));
                    }
                }

                const int kq = t - m.s0[s] - sg[s].ckpt;
                const bool last = t == m.s0[s] + m.sn[s] - 1;
                if (last || (sg[s].ckpt >= 0 && kq >= 0))
                    for (size_t i = 0; i < SS; i++) {
                        const size_t x = buf(last ? 0 : kq + 1) + i;
                        want[x] = St[i];
                        exact[x] = 0;
                    }
            }
        }

        long changed = 0;
        for (size_t i = 0; i < want.size(); i++) {
            const double got = fget(hs1.data(), i, f);
            if (exact[i])
                changed += got != want[i];
            else
                es.add(got, want[i]);
        }

        char name[64];
        snprintf(name, sizeof(name), "m5n_gdp y, state format %d", f);
        result(name, ey, 2e-5);
        snprintf(name, sizeof(name), "m5n_gdp state and checkpoints, format %d", f);
        result(name, es, f == 0 ? 2e-5 : f == 1 ? 1e-3 : 8e-3);
        snprintf(name, sizeof(name), "m5n_gdp untouched state, format %d", f);
        count(name, changed, (long)want.size());
        CK(cudaFree(dS));
    }
}

// ---- sparse MQA and its indexer: four sequences in pages of their own (shuffled page numbers), the last with all index
// keys alike (every score a tie)

struct Seq {
    int ctx;
    vector<int> pages;
    vector<float> K, V, IK;
};

struct Step {
    const char* name;
    vector<std::array<int, 3>> segs;   // sequence, first position, tokens
};

void step_meta(Meta& m, const vector<Seq>& sq, const vector<std::array<int, 3>>& segs) {
    meta_init(m);
    m.T = 0;
    m.nseg = (int)segs.size();
    for (int s = 0; s < m.nseg; s++) {
        const auto [id, p0, n] = segs[s];
        m.s0[s] = m.T, m.sn[s] = n, m.sslot[s] = id, m.sbuf[s] = 0, m.ckpt[s] = -1, m.poff[s] = m.npages;
        for (int p : sq[id].pages)
            m.page[m.npages++] = p;
        for (int i = 0; i < n; i++, m.T++)
            m.pos[m.T] = p0 + i, m.slot[m.T] = id, m.tseg[m.T] = s;
    }
}

void attention() {
    vector<Seq> sq(4);
    const int ctxs[4] = { 2600, 1500, 2049, 2300 };
    int npage = 0;
    for (int i = 0; i < 4; i++)
        npage += (ctxs[i] + KP - 1) / KP;
    vector<int> perm(npage + 5);   // a few pages nobody uses
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0, n = 0; i < 4; i++) {
        Seq& s = sq[i];
        s.ctx = ctxs[i];
        for (int p = 0; p < (s.ctx + KP - 1) / KP; p++)
            s.pages.push_back(perm[n++]);
        s.K = randn((size_t)s.ctx * AD);
        s.V = randn((size_t)s.ctx * AD);
        s.IK = randn((size_t)s.ctx * ID);
        if (i == 3)
            for (int p = 1; p < s.ctx; p++)
                std::copy(s.IK.begin(), s.IK.begin() + ID, s.IK.begin() + (size_t)p * ID);
    }
    const size_t pool = perm.size() * M5N_PAGE;

    const vector<Step> steps = {
        { "T 1", { { 0, 2599, 1 } } },
        { "T 4", { { 0, 2599, 1 }, { 1, 1499, 1 }, { 2, 2048, 1 }, { 3, 2299, 1 } } },
        { "T 8", { { 0, 2597, 3 }, { 1, 1498, 2 }, { 2, 2046, 3 } } },
        { "T 40", { { 2, 2009, 40 } } },
        { "T 100", { { 3, 2250, 50 }, { 1, 1400, 50 } } },
        { "T 300", { { 0, 2450, 150 }, { 1, 1400, 100 }, { 2, 1999, 50 } } },
    };
    const int QC = 64, cap = 4096, TM = 300;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    Meta* dm = alloc<Meta>(1);
    float *dk = alloc<float>(MTX * AD), *dv = alloc<float>(MTX * AD), *dik = alloc<float>(MTX * ID);
    float *dq = alloc<float>(TM * AH * AD), *diq = alloc<float>(TM * IH * ID), *diw = alloc<float>(TM * IH), *dout = alloc<float>(TM * AH * AD);
    float *dsc = alloc<float>((size_t)QC * cap), *dsc1 = alloc<float>(cap), *dpart = alloc<float>(M5N_PART);
    int* dsel = alloc<int>(TM * NSEL);

    for (int kvt : { KV_F16, KV_BF16, KV_F32, KV_E4M3 }) {
        void* pages = alloc<uint8_t>(pool * kv_bytes(kvt));
        CK(cudaMemset(pages, 0xff, pool * kv_bytes(kvt)));

        // the pages, through m5n_kv_put: each sequence in chunks of up to MTX positions
        auto put = [&](int T) {
            vector<float> k((size_t)T * AD), v((size_t)T * AD), ik((size_t)T * ID);
            for (int t = 0; t < T; t++) {
                const Seq& s = sq[m.slot[t]];
                std::copy_n(&s.K[(size_t)m.pos[t] * AD], AD, &k[(size_t)t * AD]);
                std::copy_n(&s.V[(size_t)m.pos[t] * AD], AD, &v[(size_t)t * AD]);
                std::copy_n(&s.IK[(size_t)m.pos[t] * ID], ID, &ik[(size_t)t * ID]);
            }
            CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dik, ik.data(), ik.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            m5n_kv_put(dk, dv, dik, pages, kvt, T, dm, 0);
        };
        for (int i = 0; i < 4; i++)
            for (int p0 = 0; p0 < sq[i].ctx; p0 += MTX) {
                step_meta(m, sq, { { i, p0, std::min(MTX, sq[i].ctx - p0) } });
                put(m.T);
            }
        // what the pages hold, per sequence (the references read these)
        auto hp = down((uint8_t*)pages, pool * kv_bytes(kvt));
        vector<vector<float>> PK(4), PV(4), PI(4);
        long bad = 0, all = 0;
        for (int i = 0; i < 4; i++) {
            const Seq& s = sq[i];
            PK[i].resize((size_t)s.ctx * AD), PV[i].resize((size_t)s.ctx * AD), PI[i].resize((size_t)s.ctx * ID);
            for (int p = 0; p < s.ctx; p++, all += 2 * AD + ID) {
                const size_t pg = s.pages[p / KP] * M5N_PAGE, row = pg + (size_t)(p % KP) * 2 * AD;
                for (int d = 0; d < AD; d++) {
                    PK[i][(size_t)p * AD + d] = fget(hp.data(), row + d, kvt);
                    PV[i][(size_t)p * AD + d] = fget(hp.data(), row + AD + d, kvt);
                    bad += PK[i][(size_t)p * AD + d] != fround(s.K[(size_t)p * AD + d], kvt);
                    bad += PV[i][(size_t)p * AD + d] != fround(s.V[(size_t)p * AD + d], kvt);
                }
                for (int d = 0; d < ID; d++) {
                    PI[i][(size_t)p * ID + d] = fget(hp.data(), pg + (size_t)KP * 2 * AD + (size_t)(p % KP) * ID + d, kvt);
                    bad += PI[i][(size_t)p * ID + d] != fround(s.IK[(size_t)p * ID + d], kvt);
                }
            }
        }
        char name[96];
        snprintf(name, sizeof(name), "m5n_kv_put, KV format %d", kvt);
        count(name, bad, all);

        Err esc, eat;
        long selbad = 0, selall = 0, refdiff = 0, alonebad = 0, aloneall = 0;
        for (const Step& stp : steps) {
            step_meta(m, sq, stp.segs);
            const int T = m.T;
            put(T);   // the step's own rows (the same values)
            auto q = randn((size_t)T * AH * AD, 2), iq = randn((size_t)T * IH * ID), iw = randu((size_t)T * IH, .05, 1);
            for (int t = 0; t < T; t++)
                for (int h = 0; h < IH; h++)
                    iw[t * IH + h] *= (t % 3 == 2 && h == 1 ? -1.f : 1.f) / sqrtf(512.f);
            CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(diq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));

            // the indexer, in chunks of queries as the layer runs it: its scores against the host's, its picks against the
            // best 2048 of those same scores (ties: the lower position)
            vector<int> sel(T * NSEL, -1);
            for (int t0 = 0; t0 < T; t0 += QC) {
                const int nq = std::min(QC, T - t0);
                m5n_idx_score(diq, diw, pages, kvt, dsc, cap, t0, nq, dm, 0);
                auto sc = down(dsc, (size_t)nq * cap);
                for (int qi = 0; qi < nq; qi++) {   // each query alone: the same bits
                    const int p = m.pos[t0 + qi];
                    if (p < NSEL)
                        continue;
                    m5n_idx_score(diq, diw, pages, kvt, dsc1, cap, t0 + qi, 1, dm, 0);
                    auto one = down(dsc1, (size_t)p + 1);
                    for (int j = 0; j <= p; j++)
                        alonebad += memcmp(&one[j], &sc[(size_t)qi * cap + j], 4) != 0;
                    aloneall += p + 1;
                }
                m5n_idx_top(dsc, cap, dsel, t0, nq, dm, 0);
                auto sl = down(dsel + t0 * NSEL, (size_t)nq * NSEL);
                for (int qi = 0; qi < nq; qi++) {
                    const int t = t0 + qi, p = m.pos[t];
                    if (p < NSEL)
                        continue;
                    const float* ik = PI[m.slot[t]].data();
                    vector<double> ref(p + 1);
                    for (int j = 0; j <= p; j++) {
                        for (int h = 0; h < IH; h++) {
                            double dot = 0;
                            for (int d = 0; d < ID; d++)
                                dot += (double)iq[((size_t)t * IH + h) * ID + d] * ik[(size_t)j * ID + d];
                            ref[j] += iw[t * IH + h] * std::max(dot, 0.);
                        }
                        esc.add(sc[(size_t)qi * cap + j], ref[j]);
                    }

                    auto order = [](const float* x, int n) {   // by the floats' order keys, as the GPU (-0 below +0)
                        auto key = [x](int i) {
                            uint32_t u;
                            memcpy(&u, &x[i], 4);
                            return u & 0x80000000u ? ~u : u | 0x80000000u;
                        };
                        vector<int> o(n);
                        std::iota(o.begin(), o.end(), 0);
                        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return key(a) > key(b); });
                        o.resize(NSEL);
                        std::sort(o.begin(), o.end());
                        return o;
                    };
                    auto want = order(&sc[(size_t)qi * cap], p + 1);
                    for (int i = 0; i < NSEL; i++)
                        selbad += sl[(size_t)qi * NSEL + i] != want[i];
                    selall += NSEL;
                    vector<float> rf(p + 1);
                    for (int j = 0; j <= p; j++)
                        rf[j] = (float)ref[j];
                    auto wr = order(rf.data(), p + 1);
                    for (int i = 0; i < NSEL; i++)
                        refdiff += !std::binary_search(want.begin(), want.end(), wr[i]);
                    std::copy_n(&sl[(size_t)qi * NSEL], NSEL, &sel[(size_t)t * NSEL]);
                    if (m.slot[t] == 3)   // all scores tie: the first 2048 positions
                        for (int i = 0; i < NSEL; i++)
                            selbad += sel[(size_t)t * NSEL + i] != i;
                }
            }

            // attention over the positions the indexer kept (or all up to pos); of long steps every 5th token, each segment's
            // last and those at 2047 and 2048
            m5n_attn(dq, pages, dsel, kvt, dout, dpart, T, dm, 0);
            auto out = down(dout, (size_t)T * AH * AD);
            for (int t = 0; t < T; t++) {
                const int p = m.pos[t];
                if (T > 40 && t % 5 && t != m.s0[m.tseg[t]] + m.sn[m.tseg[t]] - 1 && p != NSEL - 1 && p != NSEL)
                    continue;
                const float *Kp = PK[m.slot[t]].data(), *Vp = PV[m.slot[t]].data();
                vector<int> keys;
                if (p < NSEL)
                    for (int j = 0; j <= p; j++)
                        keys.push_back(j);
                else
                    keys.assign(&sel[(size_t)t * NSEL], &sel[(size_t)t * NSEL] + NSEL);
                for (int h = 0; h < AH; h++) {
                    const float* qh = &q[((size_t)t * AH + h) * AD];
                    vector<double> w(keys.size());
                    double mx = -1e300, sum = 0;
                    for (size_t i = 0; i < keys.size(); i++) {
                        double dot = 0;
                        for (int d = 0; d < AD; d++)
                            dot += (double)qh[d] * Kp[(size_t)keys[i] * AD + d];
                        w[i] = dot / 16;
                        mx = std::max(mx, w[i]);
                    }
                    for (auto& x : w)
                        sum += x = exp(x - mx);
                    double o[AD] = {};
                    for (size_t i = 0; i < keys.size(); i++)
                        for (int d = 0; d < AD; d++)
                            o[d] += w[i] * Vp[(size_t)keys[i] * AD + d];
                    for (int d = 0; d < AD; d++)
                        eat.add(out[((size_t)t * AH + h) * AD + d], o[d] / sum);
                }
            }

            snprintf(name, sizeof(name), "m5n_attn %s, KV format %d", stp.name, kvt);
            result(name, eat, 4e-3);   // f16 q, K, V and weights on the tensor cores
            eat = {};
        }

        snprintf(name, sizeof(name), "m5n_idx_score, KV format %d", kvt);
        result(name, esc, 1e-3);   // (f32 keys in f16 on the tensor cores)
        snprintf(name, sizeof(name), "m5n_idx_score alone, KV format %d", kvt);
        count(name, alonebad, aloneall);
        snprintf(name, sizeof(name), "m5n_idx_top, KV format %d", kvt);
        count(name, selbad, selall);
        printf("%-44s %ld of %ld (near ties)\n", "  picks unlike the host scores'", refdiff, selall);
        CK(cudaFree(pages));
    }
}

// ---- FFN: routing on a fake residency table (every 4th expert not resident), the plan, gather, latent norm, relu2

void ffn() {
    vector<int> slot(NE);
    for (int e = 0; e < NE; e++)
        slot[e] = e % 4 == 3 ? -1 : (e * 7) % 600;
    int* dslot = up(slot);
    const float scale = 3.16f, eps = 1e-5f;
    for (int T : { 1, 5, 300, MTX }) {
        // 12 experts' bias the same and above the rest: token 0 (all logits alike) and token 1 (theirs alike) pick tied keys,
        // so the lowest 10 of the 12
        auto lg = randn((size_t)T * NE, 2), bb = randn(NE, .086);
        bb[17] = -.91f;
        for (int e = 1; e < NE; e += 42)
            bb[e] = .5f;
        if (T > 1) {
            std::fill_n(lg.begin(), NE, 0.f);
            for (int e = 1; e < NE; e += 42)
                lg[NE + e] = 1.5f;
        }
        float *dlg = up(lg), *db = up(bb), *dwts = alloc<float>(T * MK);
        int *dids = alloc<int>(T * MK), *dng = alloc<int>(1), *dgs = alloc<int>(NE), *doff = alloc<int>(NE + 1), *drows = alloc<int>(T * MK);
        int *dpos = alloc<int>(T * MK), *dmiss = alloc<int>(1);
        m5n_route(dlg, db, scale, T, dids, dwts, dslot, dng, dgs, doff, drows, dpos, dmiss, 0);
        auto ids = down(dids, T * MK);
        auto wts = down(dwts, T * MK);

        long bad = 0, near = 0;
        Err ew;
        for (int t = 0; t < T; t++) {
            vector<double> p(NE), key(NE);
            for (int e = 0; e < NE; e++) {
                p[e] = sig(lg[(size_t)t * NE + e]);
                key[e] = p[e] + bb[e];
            }
            vector<int> o(NE);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int c) { return key[a] > key[c]; });
            double sum = 0;
            for (int k = 0; k < MK; k++) {
                const int g = ids[t * MK + k];
                if (g != o[k])
                    (fabs(key[g] - key[o[k]]) < 1e-6 ? near : bad)++;
                sum += p[g];
            }
            for (int k = 0; k < MK; k++)
                ew.add(wts[t * MK + k], p[ids[t * MK + k]] / sum * scale);
        }

        // the plan from the experts picked
        const int n = T * MK;
        vector<int> cnt(NE), want_pos(n, -1), want_rows, want_gs, want_off;
        int miss = 0;
        for (int i = 0; i < n; i++)
            slot[ids[i]] >= 0 ? cnt[ids[i]]++ : miss++;
        for (int e = 0; e < NE; e++)
            if (cnt[e]) {
                want_gs.push_back(slot[e]);
                want_off.push_back((int)want_rows.size());
                for (int i = 0; i < n; i++)
                    if (ids[i] == e) {
                        want_pos[i] = (int)want_rows.size();
                        want_rows.push_back(i / MK);
                    }
            }
        want_off.push_back((int)want_rows.size());
        const int ng = down(dng, 1)[0], nmiss = down(dmiss, 1)[0];
        long pbad = (ng != (int)want_gs.size()) + (nmiss != miss);
        if (ng == (int)want_gs.size()) {
            auto gs = down(dgs, ng), off = down(doff, ng + 1);
            auto rows = down(drows, want_rows.size()), pos = down(dpos, n);
            for (int g = 0; g < ng; g++)
                pbad += (gs[g] != want_gs[g]) + (off[g] != want_off[g]);
            pbad += off[ng] != want_off[ng];
            for (size_t r = 0; r < want_rows.size(); r++)
                pbad += rows[r] != want_rows[r];
            for (int i = 0; i < n; i++)
                pbad += pos[i] != want_pos[i];
        }

        char name[96];
        snprintf(name, sizeof(name), "m5n_route T %d: experts", T);
        count(name, bad, n);
        if (near)
            printf("  %ld near ties picked otherwise\n", near);
        snprintf(name, sizeof(name), "m5n_route T %d: weights", T);
        result(name, ew, 1e-6);
        snprintf(name, sizeof(name), "m5n_route T %d: plan (%d groups, %d misses)", T, ng, nmiss);
        count(name, pbad, n);

        // gather and the latent norm (the CPU's part yr in mapped host memory)
        const int nr = (int)want_rows.size();
        auto yd = randn((size_t)std::max(nr, 1) * DL), w = randu(DL, .4, 2.3);
        float *dyd = up(yd), *dyg = alloc<float>((size_t)T * DL), *dw = up(w), *dout = alloc<float>((size_t)T * DL);
        m5n_moe_gather(dyd, dpos, dwts, dyg, T, 0);
        auto yg = down(dyg, (size_t)T * DL);
        Err eg;
        for (int t = 0; t < T; t++)
            for (int d = 0; d < DL; d++) {
                double s = 0;
                for (int k = 0; k < MK; k++)
                    if (want_pos[t * MK + k] >= 0)
                        s += (double)wts[t * MK + k] * yd[(size_t)want_pos[t * MK + k] * DL + d];
                eg.add(yg[(size_t)t * DL + d], s);
            }
        snprintf(name, sizeof(name), "m5n_moe_gather T %d", T);
        result(name, eg, 1e-6);

        float* yr;
        CK(cudaHostAlloc(&yr, (size_t)T * DL * 4, cudaHostAllocMapped));
        float* dyr;
        CK(cudaHostGetDevicePointer(&dyr, yr, 0));
        int* dn = alloc<int>(1);
        for (int c = 0; c < 3; c++) {   // yg + yr; yg alone (yr not read: NaN); yr alone
            const int nm = c == 1 ? 0 : 3;
            CK(cudaMemcpy(dn, &nm, 4, cudaMemcpyHostToDevice));
            auto r = randn((size_t)T * DL, .5);
            for (size_t i = 0; i < r.size(); i++)
                yr[i] = c == 1 ? NAN : r[i];
            m5n_latent_norm(c == 2 ? nullptr : dyg, dyr, dn, dw, eps, dout, T, 0);
            auto out = down(dout, (size_t)T * DL);
            Err el;
            for (int t = 0; t < T; t++) {
                vector<double> x(DL);
                double ss = 0;
                for (int d = 0; d < DL; d++) {
                    x[d] = (c == 2 ? 0. : yg[(size_t)t * DL + d]) + (c == 1 ? 0. : r[(size_t)t * DL + d]);
                    ss += x[d] * x[d];
                }
                const double rs = 1 / sqrt(ss / DL + eps);
                for (int d = 0; d < DL; d++)
                    el.add(out[(size_t)t * DL + d], x[d] * rs * w[d]);
            }
            const char* what[3] = { "yg + yr", "yg", "yr" };
            snprintf(name, sizeof(name), "m5n_latent_norm T %d (%s)", T, what[c]);
            result(name, el, 1e-5);
        }
        CK(cudaFreeHost(yr));
    }

    const size_t n = 100003;
    auto x = randn(n, 20);
    float *dx = up(x), *dh = alloc<float>(n);
    for (int inplace = 0; inplace < 2; inplace++) {
        m5n_relu2(dx, inplace ? dx : dh, n, 16.f, 0);
        auto h = down(inplace ? dx : dh, n);
        Err e;
        for (size_t i = 0; i < n; i++) {
            const double r = std::max(0., 16 * tanh(x[i] / 16.));
            e.add(h[i], r * r);
        }
        result(inplace ? "m5n_relu2 (in place)" : "m5n_relu2", e, 1e-6);
    }
}

// ---- quant fusions, m5n_gemvf2, m5n_gdp_fused

void check_q32(const char* name, const vector<float>& ref, const vector<int8_t>& aq, const vector<float>& as) {
    long bad_s = 0, bad_q = 0;
    const size_t nb = ref.size() / 32;
    for (size_t b = 0; b < nb; b++) {
        float amax = 0.f;
        for (int j = 0; j < 32; j++)
            amax = std::max(amax, fabsf(ref[b * 32 + j]));
        const float s = amax / 127.0f;
        bad_s += as[b] != s;
        for (int j = 0; j < 32; j++) {
            const int8_t q = s > 0.f ? (int8_t)std::lrintf(ref[b * 32 + j] / s) : 0;
            bad_q += aq[b * 32 + j] != q;
        }
    }
    char label[96];
    snprintf(label, sizeof(label), "%s (scales + int8)", name);
    count(label, bad_s + bad_q, (long)(nb + ref.size()));
}

void quant_fusions() {
    const int T = 5;
    const float eps = 1e-5f, leps = 1e-6f;

    // m5n_read_quant (with and without out)
    {
        auto R = randn((size_t)T * DR), lg = randu(3, -3, 3), w = randu(D, .4, 2.3);
        float *dR = up(R), *dlg = up(lg), *dw = up(w), *dout = alloc<float>((size_t)T * D), *dout2 = alloc<float>((size_t)T * D);
        int8_t* daq = alloc<int8_t>((size_t)T * D);
        float* das = alloc<float>((size_t)T * D / 32);
        m5n_read(dR, dlg, dw, eps, dout, T, 0);
        auto ref = down(dout, (size_t)T * D);
        for (int wo = 0; wo < 2; wo++) {
            m5n_read_quant(dR, dlg, dw, eps, wo ? dout2 : nullptr, daq, das, T, 0);
            auto aq = down(daq, (size_t)T * D);
            auto as = down(das, (size_t)T * D / 32);
            check_q32(wo ? "m5n_read_quant (with out)" : "m5n_read_quant (no out)", ref, aq, as);
            if (wo) {
                auto o2 = down(dout2, (size_t)T * D);
                long bad = 0;
                for (size_t i = 0; i < ref.size(); i++)
                    bad += o2[i] != ref[i];
                count("m5n_read_quant out exact", bad, (long)ref.size());
            }
        }
        free_all(dR, dlg, dw, dout, dout2, daq, das);
    }

    // m5n_gate_norm_quant
    {
        auto o = randn((size_t)T * GH * GV), z = randn((size_t)T * GH * GV, 2), w = randu(GH * GV, .4, 2.3);
        float *dO = up(o), *dz = up(z), *dw = up(w), *dy = alloc<float>(o.size());
        int8_t* daq = alloc<int8_t>(o.size());
        float* das = alloc<float>(o.size() / 32);
        m5n_gate_norm(dO, dz, dw, eps, dy, T, 0);
        auto ref = down(dy, o.size());
        m5n_gate_norm_quant(dO, dz, dw, eps, daq, das, T, 0);
        check_q32("m5n_gate_norm_quant", ref, down(daq, o.size()), down(das, o.size() / 32));
        free_all(dO, dz, dw, dy, daq, das);
    }

    // m5n_layernorm_quant (n = 3072)
    {
        auto x = randn((size_t)T * D, 2), w = randu(D, .5, 1.5), b = randn(D, .3);
        float *dx = up(x), *dw = up(w), *db = up(b), *dy = alloc<float>(x.size());
        int8_t* daq = alloc<int8_t>(x.size());
        float* das = alloc<float>(x.size() / 32);
        m5n_layernorm(dx, dw, db, dy, T, D, leps, 0);
        auto ref = down(dy, x.size());
        m5n_layernorm_quant(dx, dw, db, daq, das, T, D, leps, 0);
        check_q32("m5n_layernorm_quant n 3072", ref, down(daq, x.size()), down(das, x.size() / 32));
        free_all(dx, dw, db, dy, daq, das);
    }

    // m5n_relu2_quant (negatives, exact zeros, NaN, large values)
    {
        const size_t n = 4096 * 7;
        auto x = randn(n, 20);
        x[3] = 0.f;
        x[17] = -0.f;
        x[33] = NAN;
        for (int j = 64; j < 96; j++)
            x[j] = -5.f;   // all-zero 32-element group (s == 0)
        float *dx = up(x), *dh = alloc<float>(n);
        int8_t* daq = alloc<int8_t>(n);
        float* das = alloc<float>(n / 32);
        m5n_relu2(dx, dh, n, 16.f, 0);
        auto ref = down(dh, n);
        m5n_relu2_quant(dx, daq, das, n, 16.f, 0);
        check_q32("m5n_relu2_quant", ref, down(daq, n), down(das, n / 32));
        free_all(dx, dh, daq, das);
    }

    // m5n_latent_norm_quant (yg + yr, yg, yr)
    {
        auto yg = randn((size_t)T * DL), w = randu(DL, .4, 2.3);
        float *dyg = up(yg), *dw = up(w), *dout = alloc<float>((size_t)T * DL);
        int8_t* daq = alloc<int8_t>((size_t)T * DL);
        float* das = alloc<float>((size_t)T * DL / 32);
        float* yr;
        CK(cudaHostAlloc(&yr, (size_t)T * DL * 4, cudaHostAllocMapped));
        float* dyr;
        CK(cudaHostGetDevicePointer(&dyr, yr, 0));
        int* dn = alloc<int>(1);
        const char* what[3] = { "m5n_latent_norm_quant (yg+yr)", "m5n_latent_norm_quant (yg)", "m5n_latent_norm_quant (yr)" };
        for (int c = 0; c < 3; c++) {
            const int nm = c == 1 ? 0 : 3;
            CK(cudaMemcpy(dn, &nm, 4, cudaMemcpyHostToDevice));
            auto r = randn((size_t)T * DL, .5);
            for (size_t i = 0; i < r.size(); i++)
                yr[i] = c == 1 ? NAN : r[i];
            m5n_latent_norm(c == 2 ? nullptr : dyg, dyr, dn, dw, eps, dout, T, 0);
            auto ref = down(dout, (size_t)T * DL);
            m5n_latent_norm_quant(c == 2 ? nullptr : dyg, dyr, dn, dw, eps, daq, das, T, 0);
            check_q32(what[c], ref, down(daq, (size_t)T * DL), down(das, (size_t)T * DL / 32));
        }
        CK(cudaFreeHost(yr));
        free_all(dyg, dw, dout, daq, das, dn);
    }
}

void gemvf2() {
    const int N1 = 24, N2 = 72, K = D;
    auto W1 = randn((size_t)N1 * K, .3), W2 = randn((size_t)N2 * K, .3);
    float *dW1 = up(W1), *dW2 = up(W2);
    for (int M : { 1, 2, 4, 7 }) {
        auto X = randn((size_t)M * K);
        float *dX = up(X), *dY1 = alloc<float>((size_t)M * N1), *dY2 = alloc<float>((size_t)M * N2);
        m5n_gemvf2(dW1, N1, dY1, dW2, N2, dY2, dX, M, K, 0);
        auto Y1 = down(dY1, (size_t)M * N1), Y2 = down(dY2, (size_t)M * N2);
        Err e;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N1; n++) {
                double s = 0;
                for (int k = 0; k < K; k++)
                    s += (double)W1[(size_t)n * K + k] * X[(size_t)m * K + k];
                e.add(Y1[(size_t)m * N1 + n], s);
            }
            for (int n = 0; n < N2; n++) {
                double s = 0;
                for (int k = 0; k < K; k++)
                    s += (double)W2[(size_t)n * K + k] * X[(size_t)m * K + k];
                e.add(Y2[(size_t)m * N2 + n], s);
            }
        }
        char name[64];
        snprintf(name, sizeof(name), "m5n_gemvf2 M %d", M);
        result(name, e, 1e-5);
        // Single-matrix mode (N2 = 0: router / iw)
        m5n_gemvf2(dW1, N1, dY1, nullptr, 0, nullptr, dX, M, K, 0);
        auto Y1s = down(dY1, (size_t)M * N1);
        long bad_s = 0;
        for (size_t i = 0; i < Y1s.size(); i++)
            bad_s += Y1s[i] != Y1[i];
        snprintf(name, sizeof(name), "m5n_gemvf2 single-mat M %d", M);
        count(name, bad_s, (long)Y1s.size());
        free_all(dX, dY1, dY2);
    }
    CK(cudaFree(dW1)); CK(cudaFree(dW2));
}

void gdp_fused() {
    constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV, GC = GQ + GKW + GVW;
    struct Seg {
        int slot, n, sbuf, ckpt;
    };
    const Seg sg[] = { { 0, 4, 2, 0 }, { 2, 2, 1, 0 }, { 4, 5, 0, -1 }, { 1, 3, 0, 1 }, { 3, 1, 0, -1 } };
    const int nseg = 5, nslot = 5, n2 = 3, nc = 2, nb = 4;
    const float eps = 1e-5f;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    meta_init(m);
    m.n2 = n2, m.nc = nc, m.nb = nb, m.nseg = nseg, m.T = 0;
    for (int s = 0; s < nseg; s++) {
        m.s0[s] = m.T, m.sn[s] = sg[s].n, m.sslot[s] = sg[s].slot, m.sbuf[s] = sg[s].sbuf, m.ckpt[s] = sg[s].ckpt, m.poff[s] = 0;
        for (int i = 0; i < sg[s].n; i++, m.T++)
            m.pos[m.T] = 100 + i, m.slot[m.T] = sg[s].slot, m.tseg[m.T] = s;
    }
    const int T = m.T, nbuf = (int)sbuf_first(nslot, n2, nc, nb);
    const size_t SS = (size_t)GH * GK * GV, sstride = SS + 32, cstride = (size_t)3 * GC + 16;

    auto q = randn((size_t)T * GQ), k = randn((size_t)T * GKW), v = randn((size_t)T * GVW);
    auto a = randn((size_t)T * GH, 1.5), b = randn((size_t)T * GH * GN, 1.5), z = randn((size_t)T * GH * GV, 2);
    auto cq = randn((size_t)GQ * 4, .5), ck = randn((size_t)GKW * 4, .5), cv = randn((size_t)GVW * 4, .5);
    auto A_log = randu(GH, -2, 1), dtb = randu(GH, -1, 1), onorm = randu(GH * GV, .4, 2.3);
    for (int i = 0; i < 6; i++)
        a[(size_t)rng() % a.size()] = 25;
    auto S0 = randn(nbuf * sstride, .3), C0 = randn(nbuf * cstride, .3);

    float *dq = up(q), *dk = up(k), *dv = up(v), *da = up(a), *db = up(b), *dz = up(z);
    float *dcq = up(cq), *dck = up(ck), *dcv = up(cv), *dA = up(A_log), *ddt = up(dtb), *don = up(onorm);
    float* dy = alloc<float>((size_t)T * GH * GV);
    int8_t* daq = alloc<int8_t>((size_t)T * GH * GV);
    float* das = alloc<float>((size_t)T * GH * GV / 32);
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));

    for (int f = 0; f < 3; f++) {
        vector<uint8_t> hs(nbuf * sstride * fbytes(f));
        for (size_t i = 0; i < nbuf * sstride; i++)
            fput(hs.data(), i, f, S0[i]);

        // run both float output and fused quant32 output
        void* dS = up(hs);
        float* dC = up(C0);
        m5n_gdp_fused(dq, dk, dv, da, db, dz, dcq, dck, dcv, dA, ddt, don, eps, dC, cstride, dS, f, sstride, dy, nullptr, nullptr, T, dm,
                      0);
        CK(cudaDeviceSynchronize());
        auto y = down(dy, (size_t)T * GH * GV);
        auto hs1 = down((uint8_t*)dS, hs.size());
        auto hc1 = down(dC, C0.size());
        CK(cudaFree(dS)); CK(cudaFree(dC));

        dS = up(hs);
        dC = up(C0);
        m5n_gdp_fused(dq, dk, dv, da, db, dz, dcq, dck, dcv, dA, ddt, don, eps, dC, cstride, dS, f, sstride, nullptr, daq, das, T, dm, 0);
        CK(cudaDeviceSynchronize());
        auto aq = down(daq, (size_t)T * GH * GV);
        auto as = down(das, (size_t)T * GH * GV / 32);
        CK(cudaFree(dS)); CK(cudaFree(dC));

        // host double-precision reference (conv4+SiLU -> L2 -> GDP -> gate_norm)
        vector<double> wantS(nbuf * sstride), wantC(C0.begin(), C0.end());
        vector<char> exactS(nbuf * sstride, 1), exactC(nbuf * cstride, 1);
        for (size_t i = 0; i < wantS.size(); i++)
            wantS[i] = fget(hs.data(), i, f);
        Err ey, es, ec;
        for (int s = 0; s < nseg; s++) {
            const int slot = sg[s].slot, cnt = sbuf_count(slot, n2, nc, nb);
            const size_t first = sbuf_first(slot, n2, nc, nb);
            auto sbuf_i = [&](int ahead) { return (first + (sg[s].sbuf + ahead) % cnt) * sstride; };
            auto cbuf_i = [&](int ahead) { return (first + (sg[s].sbuf + ahead) % cnt) * cstride; };
            vector<double> St(SS), Ct(3 * GC);
            for (size_t i = 0; i < SS; i++)
                St[i] = wantS[sbuf_i(0) + i];
            for (size_t i = 0; i < 3 * GC; i++)
                Ct[i] = wantC[cbuf_i(0) + i];
            for (int t = m.s0[s]; t < m.s0[s] + m.sn[s]; t++) {
                // conv4 + SiLU on q, k, v
                vector<double> qc(GQ), kc(GKW), vc(GVW);
                auto conv_step = [&](const vector<float>& in, size_t in_off, int C, const vector<float>& cw, size_t tail_off,
                                     vector<double>& out) {
                    for (int c = 0; c < C; c++) {
                        double t0 = Ct[tail_off + c], t1 = Ct[tail_off + C + c], t2 = Ct[tail_off + 2 * C + c];
                        double x = in[in_off + c];
                        double o = cw[c * 4] * t0 + cw[c * 4 + 1] * t1 + cw[c * 4 + 2] * t2 + cw[c * 4 + 3] * x;
                        Ct[tail_off + c] = t1;
                        Ct[tail_off + C + c] = t2;
                        Ct[tail_off + 2 * C + c] = x;
                        out[c] = o * sig(o);
                    }
                };
                conv_step(q, (size_t)t * GQ, GQ, cq, 0, qc);
                conv_step(k, (size_t)t * GKW, GKW, ck, 3 * GQ, kc);
                conv_step(v, (size_t)t * GVW, GVW, cv, 3 * (GQ + GKW), vc);

                // L2 head norm on qc (GH x GK) and kc (GH*GN x GK)
                auto l2n = [](vector<double>& x, int heads) {
                    for (int h = 0; h < heads; h++) {
                        double ss = 0;
                        for (int i = 0; i < GK; i++)
                            ss += x[h * GK + i] * x[h * GK + i];
                        const double rs = 1.0 / sqrt(ss + 1e-6);
                        for (int i = 0; i < GK; i++)
                            x[h * GK + i] *= rs;
                    }
                };
                l2n(qc, GH);
                l2n(kc, GH * GN);

                // GDP + gate_norm per head
                for (int h = 0; h < GH; h++) {
                    double* M = &St[(size_t)h * GK * GV];
                    const double xa = a[(size_t)t * GH + h] + dtb[h], sp = xa > 20 ? xa : log1p(exp(xa));
                    const double decay = exp(-exp((double)A_log[h]) * sp);
                    for (int x = 0; x < GN; x++) {
                        const double* kk = &kc[(h * GN + x) * GK];
                        const double* vv = &vc[(h * GN + x) * GV];
                        const double beta = sig(b[((size_t)t * GH + h) * GN + x]);
                        if (!x)
                            for (int i = 0; i < GK * GV; i++)
                                M[i] *= decay;
                        for (int j = 0; j < GV; j++) {
                            double mem = 0;
                            for (int i = 0; i < GK; i++)
                                mem += M[i * GV + j] * kk[i];
                            const double e = beta * (vv[j] - mem);
                            for (int i = 0; i < GK; i++)
                                M[i * GV + j] += kk[i] * e;
                        }
                    }
                    double gx[GV], ss = 0;
                    for (int j = 0; j < GV; j++) {
                        double o = 0;
                        for (int i = 0; i < GK; i++)
                            o += M[i * GV + j] * qc[h * GK + i];
                        const double ov = o / sqrt((double)GK);
                        const double zv = z[((size_t)t * GH + h) * GV + j];
                        gx[j] = ov * zv * sig(zv);
                        ss += gx[j] * gx[j];
                    }
                    const double rs = 1.0 / sqrt(ss / GV + eps);
                    for (int j = 0; j < GV; j++)
                        ey.add(y[((size_t)t * GH + h) * GV + j], gx[j] * rs * onorm[h * GV + j]);
                }

                const int kq = t - m.s0[s] - sg[s].ckpt;
                const bool last = t == m.s0[s] + m.sn[s] - 1;
                if (last || (sg[s].ckpt >= 0 && kq >= 0)) {
                    const int ah = last ? 0 : kq + 1;
                    for (size_t i = 0; i < SS; i++) {
                        const size_t x = sbuf_i(ah) + i;
                        wantS[x] = St[i];
                        exactS[x] = 0;
                    }
                    for (size_t i = 0; i < 3 * GC; i++) {
                        const size_t x = cbuf_i(ah) + i;
                        wantC[x] = Ct[i];
                        exactC[x] = 0;
                    }
                }
            }
        }

        long changedS = 0, changedC = 0;
        for (size_t i = 0; i < wantS.size(); i++) {
            const double got = fget(hs1.data(), i, f);
            if (exactS[i])
                changedS += got != wantS[i];
            else
                es.add(got, wantS[i]);
        }
        for (size_t i = 0; i < wantC.size(); i++) {
            if (exactC[i])
                changedC += hc1[i] != C0[i];
            else
                ec.add(hc1[i], wantC[i]);
        }

        char name[96];
        snprintf(name, sizeof(name), "m5n_gdp_fused y, state format %d", f);
        result(name, ey, 3e-5);
        snprintf(name, sizeof(name), "m5n_gdp_fused quant32, state format %d", f);
        check_q32(name, y, aq, as);
        snprintf(name, sizeof(name), "m5n_gdp_fused S & ckpts, format %d", f);
        result(name, es, f == 0 ? 2e-5 : f == 1 ? 1e-3 : 8e-3);
        snprintf(name, sizeof(name), "m5n_gdp_fused ctail & ckpts, format %d", f);
        result(name, ec, 1e-6);
        snprintf(name, sizeof(name), "m5n_gdp_fused untouched S+ctail, fmt %d", f);
        count(name, changedS + changedC, (long)(wantS.size() + wantC.size()));
    }
    free_all(dq, dk, dv, da, db, dz, dcq, dck, dcv, dA, ddt, don, dy, daq, das, dm);
}

// ---- chunk-parallel WY prefill GDP (T >= 64) — multi-segment (WY + tail + ckpt + short) + long 4096-token horizon

void gdp_wy() {
    auto unit = [](vector<float>& x, int hd) {
        for (size_t r = 0; r < x.size() / hd; r++) {
            double ss = 0;
            for (int i = 0; i < hd; i++)
                ss += (double)x[r * hd + i] * x[r * hd + i];
            for (int i = 0; i < hd; i++)
                x[r * hd + i] = (float)(x[r * hd + i] / sqrt(ss));
        }
    };

    // 1. Multi-segment mixed wave (T = 144):
    //    seg 0: 7 (short, offset 0) -> forces seg 1 to unaligned offset 7
    //    seg 1: 37 (offset 7: 2 WY chunks + 5 tail)
    //    seg 2: 16 (offset 44: exact 1 WY chunk, 0 tail)
    //    seg 3: 20 (offset 60, ckpt=17: >= 16 with ckpt -> scalar fallback + checkpoints)
    //    seg 4: 64 (offset 80: 4 WY chunks)
    {
        struct Seg {
            int slot, n, sbuf, ckpt;
        };
        const Seg sg[] = { { 3, 7, 0, -1 }, { 0, 37, 2, -1 }, { 4, 16, 0, -1 }, { 1, 20, 1, 17 }, { 2, 64, 0, -1 } };
        const int nseg = 5, nslot = 5, n2 = 3, nc = 2, nb = 4;
        auto hm = make_unique<Meta>();
        Meta& m = *hm;
        meta_init(m);
        m.n2 = n2, m.nc = nc, m.nb = nb, m.nseg = nseg, m.T = 0;
        for (int s = 0; s < nseg; s++) {
            m.s0[s] = m.T, m.sn[s] = sg[s].n, m.sslot[s] = sg[s].slot, m.sbuf[s] = sg[s].sbuf, m.ckpt[s] = sg[s].ckpt, m.poff[s] = 0;
            for (int i = 0; i < sg[s].n; i++, m.T++)
                m.pos[m.T] = 100 + i, m.slot[m.T] = sg[s].slot, m.tseg[m.T] = s;
        }
        const int T = m.T, nbuf = (int)sbuf_first(nslot, n2, nc, nb);
        const size_t SS = (size_t)GH * GK * GV, stride = SS + 32;

        auto q = randn((size_t)T * GH * GK), k = randn((size_t)T * GH * GN * GK), v = randn((size_t)T * GH * GN * GV);
        auto a = randn((size_t)T * GH, 1.5), b = randn((size_t)T * GH * GN, 1.5), A_log = randu(GH, -2, 1), dtb = randu(GH, -1, 1);
        unit(q, GK);
        unit(k, GK);
        for (int i = 0; i < 16; i++)
            a[(size_t)rng() % a.size()] = 25;
        float *dq = up(q), *dk = up(k), *dv = up(v), *da = up(a), *db = up(b), *dA = up(A_log), *ddt = up(dtb);
        float* dy = alloc<float>((size_t)T * GH * GV);
        Meta* dm = alloc<Meta>(1);
        CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
        auto S0 = randn(nbuf * stride, .3);

        for (int f = 0; f < 3; f++) {
            vector<uint8_t> hs(nbuf * stride * fbytes(f));
            for (size_t i = 0; i < nbuf * stride; i++)
                fput(hs.data(), i, f, S0[i]);
            void* dS = up(hs);
            m5n_gdp(dq, dk, dv, da, db, dA, ddt, dS, f, stride, dy, T, dm, 0);
            CK(cudaDeviceSynchronize());
            auto y = down(dy, (size_t)T * GH * GV);
            auto hs1 = down((uint8_t*)dS, hs.size());

            vector<double> want(nbuf * stride);
            vector<char> exact(nbuf * stride, 1);
            for (size_t i = 0; i < want.size(); i++)
                want[i] = fget(hs.data(), i, f);
            Err ey, es;
            for (int s = 0; s < nseg; s++) {
                const int slot = sg[s].slot, cnt = sbuf_count(slot, n2, nc, nb);
                const size_t first = sbuf_first(slot, n2, nc, nb);
                auto buf = [&](int ahead) { return (first + (sg[s].sbuf + ahead) % cnt) * stride; };
                vector<double> St(SS);
                for (size_t i = 0; i < SS; i++)
                    St[i] = want[buf(0) + i];
                for (int t = m.s0[s]; t < m.s0[s] + m.sn[s]; t++) {
                    for (int h = 0; h < GH; h++) {
                        double* M = &St[(size_t)h * GK * GV];
                        const double xa = a[(size_t)t * GH + h] + dtb[h], sp = xa > 20 ? xa : log1p(exp(xa));
                        const double decay = exp(-exp((double)A_log[h]) * sp);
                        for (int x = 0; x < GN; x++) {
                            const float* kk = &k[(((size_t)t * GH + h) * GN + x) * GK];
                            const float* vv = &v[(((size_t)t * GH + h) * GN + x) * GV];
                            const double beta = sig(b[((size_t)t * GH + h) * GN + x]);
                            if (!x)
                                for (int i = 0; i < GK * GV; i++)
                                    M[i] *= decay;
                            for (int j = 0; j < GV; j++) {
                                double mem = 0;
                                for (int i = 0; i < GK; i++)
                                    mem += M[i * GV + j] * kk[i];
                                const double e = beta * (vv[j] - mem);
                                for (int i = 0; i < GK; i++)
                                    M[i * GV + j] += kk[i] * e;
                            }
                        }
                        for (int j = 0; j < GV; j++) {
                            double o = 0;
                            for (int i = 0; i < GK; i++)
                                o += M[i * GV + j] * q[((size_t)t * GH + h) * GK + i];
                            ey.add(y[((size_t)t * GH + h) * GV + j], o / sqrt((double)GK));
                        }
                    }
                    const int kq = t - m.s0[s] - sg[s].ckpt;
                    const bool last = t == m.s0[s] + m.sn[s] - 1;
                    if (last || (sg[s].ckpt >= 0 && kq >= 0))
                        for (size_t i = 0; i < SS; i++) {
                            const size_t x = buf(last ? 0 : kq + 1) + i;
                            want[x] = St[i];
                            exact[x] = 0;
                        }
                }
            }

            long changed = 0;
            for (size_t i = 0; i < want.size(); i++) {
                const double got = fget(hs1.data(), i, f);
                if (exact[i])
                    changed += got != want[i];
                else
                    es.add(got, want[i]);
            }
            char name[64];
            snprintf(name, sizeof(name), "m5n_gdp WY T %d y, format %d", T, f);
            result(name, ey, 2e-3);
            snprintf(name, sizeof(name), "m5n_gdp WY T %d state/ckpts, fmt %d", T, f);
            result(name, es, f == 0 ? 2e-3 : f == 1 ? 2e-3 : 8e-3);
            snprintf(name, sizeof(name), "m5n_gdp WY T %d untouched, fmt %d", T, f);
            count(name, changed, (long)want.size());
            CK(cudaFree(dS));
        }
        free_all(dq, dk, dv, da, db, dA, ddt, dy, dm);
    }

    // 2. Long-horizon drift check (T = 4096 = 256 consecutive WY chunks, 4 sampled heads vs FP64 reference, sfmt 0 and 2)
    {
        const int T = 4096;
        auto hm = make_unique<Meta>();
        Meta& m = *hm;
        meta_init(m);
        m.n2 = 0, m.nc = 0, m.nb = 1, m.nseg = 1, m.T = T;
        m.s0[0] = 0, m.sn[0] = T, m.sslot[0] = 0, m.sbuf[0] = 0, m.ckpt[0] = -1, m.poff[0] = 0;
        for (int i = 0; i < T; i++)
            m.pos[i] = i, m.slot[i] = 0, m.tseg[i] = 0;
        const size_t SS = (size_t)GH * GK * GV;
        auto q = randn((size_t)T * GH * GK), k = randn((size_t)T * GH * GN * GK), v = randn((size_t)T * GH * GN * GV);
        auto a = randn((size_t)T * GH, 1.5), b = randn((size_t)T * GH * GN, 1.5), A_log = randu(GH, -3, 0.5), dtb = randu(GH, -2, 0.5);
        unit(q, GK);
        unit(k, GK);
        float *dq = up(q), *dk = up(k), *dv = up(v), *da = up(a), *db = up(b), *dA = up(A_log), *ddt = up(dtb);
        float* dy = alloc<float>((size_t)T * GH * GV);
        Meta* dm = alloc<Meta>(1);
        CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
        auto S0 = randn(SS, .3);

        for (int f : { 0, 2 }) {
            vector<uint8_t> hs(SS * fbytes(f));
            for (size_t i = 0; i < SS; i++)
                fput(hs.data(), i, f, S0[i]);
            void* dS = up(hs);
            m5n_gdp(dq, dk, dv, da, db, dA, ddt, dS, f, SS, dy, T, dm, 0);
            CK(cudaDeviceSynchronize());
            auto y = down(dy, (size_t)T * GH * GV);
            auto hs1 = down((uint8_t*)dS, hs.size());
            CK(cudaFree(dS));

            Err ey, es;
            for (int h : { 0, 7, 15, 23 }) {
                vector<double> M(GK * GV);
                for (int i = 0; i < GK * GV; i++)
                    M[i] = fget(hs.data(), (size_t)h * GK * GV + i, f);
                for (int t = 0; t < T; t++) {
                    const double xa = a[(size_t)t * GH + h] + dtb[h], sp = xa > 20 ? xa : log1p(exp(xa));
                    const double decay = exp(-exp((double)A_log[h]) * sp);
                    for (int x = 0; x < GN; x++) {
                        const float* kk = &k[(((size_t)t * GH + h) * GN + x) * GK];
                        const float* vv = &v[(((size_t)t * GH + h) * GN + x) * GV];
                        const double beta = sig(b[((size_t)t * GH + h) * GN + x]);
                        if (!x)
                            for (int i = 0; i < GK * GV; i++)
                                M[i] *= decay;
                        for (int j = 0; j < GV; j++) {
                            double mem = 0;
                            for (int i = 0; i < GK; i++)
                                mem += M[i * GV + j] * kk[i];
                            const double e = beta * (vv[j] - mem);
                            for (int i = 0; i < GK; i++)
                                M[i * GV + j] += kk[i] * e;
                        }
                    }
                    for (int j = 0; j < GV; j++) {
                        double o = 0;
                        for (int i = 0; i < GK; i++)
                            o += M[i * GV + j] * q[((size_t)t * GH + h) * GK + i];
                        ey.add(y[((size_t)t * GH + h) * GV + j], o / sqrt((double)GK));
                    }
                }
                for (int i = 0; i < GK * GV; i++)
                    es.add(fget(hs1.data(), (size_t)h * GK * GV + i, f), M[i]);
            }
            char name[64];
            snprintf(name, sizeof(name), "m5n_gdp WY T 4096 y, format %d", f);
            result(name, ey, 3e-3);
            snprintf(name, sizeof(name), "m5n_gdp WY T 4096 final S, format %d", f);
            result(name, es, f == 0 ? 3e-3 : 1e-2);
        }
        free_all(dq, dk, dv, da, db, dA, ddt, dy, dm);
    }
}

void conv_silu_par() {
    constexpr int GQ = GH * GK, GKW = GH * GN * GK, GVW = GH * GN * GV, GC = GQ + GKW + GVW;
    struct Seg {
        int slot, n, sbuf, ckpt;
    };
    // 1. Multi-segment stress test crossing 64-token tile boundaries:
    //   [0,4) ckpt on slot 0 | [4,62) mid-tile 0 | [62,65) crosses tile 0->1 w/ ckpt on slot 1
    //   [65,66) len 1 | [66,128) ends at tile 2 | [128,192) exact full tile (fast path direct tail)
    //   [192,193) len 1 at tile 3 | [193,255) mid-tile 3 | [255,257) len 2 crossing tile 3->4 w/ ckpt on slot 2
    //   [257,457) multi-tile long segment
    const Seg sg[] = {
        { 0, 4, 2, 0 },   { 3, 58, 0, -1 }, { 1, 3, 1, 0 }, { 4, 1, 0, -1 }, { 5, 62, 0, -1 },
        { 6, 64, 0, -1 }, { 7, 1, 0, -1 },  { 8, 62, 0, -1 }, { 2, 2, 1, 0 }, { 9, 200, 0, -1 },
    };
    const int nseg = (int)(sizeof(sg) / sizeof(sg[0])), nslot = 10, n2 = 3, nc = 2, nb = 4;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    meta_init(m);
    m.n2 = n2, m.nc = nc, m.nb = nb, m.nseg = nseg, m.T = 0;
    for (int s = 0; s < nseg; s++) {
        m.s0[s] = m.T, m.sn[s] = sg[s].n, m.sslot[s] = sg[s].slot, m.sbuf[s] = sg[s].sbuf, m.ckpt[s] = sg[s].ckpt, m.poff[s] = 0;
        for (int i = 0; i < sg[s].n; i++, m.T++)
            m.pos[m.T] = 50 + i, m.slot[m.T] = sg[s].slot, m.tseg[m.T] = s;
    }
    const int T = m.T, nbuf = (int)sbuf_first(nslot, n2, nc, nb);
    const size_t tstride = (size_t)3 * GC + 16;   // mirrors sC stride across slots/buffers
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));

    struct Case {
        const char* tag;
        int C;
        size_t off;
    };
    const Case cases[] = { { "GQ", GQ, 0 }, { "GKW", GKW, (size_t)3 * GQ } };

    auto tail0 = randn((size_t)nbuf * tstride, .5);
    float* dtail = up(tail0);
    float* dtmp = alloc<float>((size_t)T * D);   // exact x scratch capacity in rt/m5n.h

    auto want_tail = tail0;
    for (const auto& cs : cases) {
        const int C = cs.C;
        auto x = randn((size_t)T * C, 1.2);
        auto w = randn((size_t)C * 4, .4);
        float *dx = up(x), *dw = up(w);

        m5n_conv_silu_par(dx, dtail + cs.off, tstride, dw, dtmp, T, C, dm, 0);
        CK(cudaDeviceSynchronize());
        auto got_x = down(dx, (size_t)T * C);

        // Reference on host
        vector<double> ref_x((size_t)T * C);
        for (int s = 0; s < nseg; s++) {
            const int slot = m.sslot[s], sb = m.s0[s], sn = m.sn[s];
            const size_t bf = sbuf_first(slot, n2, nc, nb);
            const int bc = sbuf_count(slot, n2, nc, nb);
            const size_t b0 = (bf + m.sbuf[s]) * tstride + cs.off;
            vector<float> h0(C), h1(C), h2(C);
            for (int c = 0; c < C; c++) {
                h0[c] = want_tail[b0 + c];
                h1[c] = want_tail[b0 + C + c];
                h2[c] = want_tail[b0 + (size_t)2 * C + c];
            }
            for (int i = 0; i < sn; i++) {
                const int t = sb + i;
                for (int c = 0; c < C; c++) {
                    const float in = x[(size_t)t * C + c];
                    const double o = (double)w[(size_t)c * 4] * h0[c] + (double)w[(size_t)c * 4 + 1] * h1[c] +
                                     (double)w[(size_t)c * 4 + 2] * h2[c] + (double)w[(size_t)c * 4 + 3] * in;
                    h0[c] = h1[c];
                    h1[c] = h2[c];
                    h2[c] = in;
                    ref_x[(size_t)t * C + c] = o * sig(o);
                }
                for (int h = 0; h < C / GK; h++) {
                    double ss = 0;
                    for (int d = 0; d < GK; d++) {
                        const double v = ref_x[(size_t)t * C + h * GK + d];
                        ss += v * v;
                    }
                    const double sc = 1.0 / sqrt(ss + 1e-6);
                    for (int d = 0; d < GK; d++)
                        ref_x[(size_t)t * C + h * GK + d] *= sc;
                }
                if (m.ckpt[s] >= 0 && i >= m.ckpt[s] && i < sn - 1) {
                    const int ahead = i - m.ckpt[s] + 1;
                    const size_t bk = (bf + (m.sbuf[s] + ahead) % bc) * tstride + cs.off;
                    for (int c = 0; c < C; c++) {
                        want_tail[bk + c] = h0[c];
                        want_tail[bk + C + c] = h1[c];
                        want_tail[bk + (size_t)2 * C + c] = h2[c];
                    }
                }
            }
            for (int c = 0; c < C; c++) {
                want_tail[b0 + c] = h0[c];
                want_tail[b0 + C + c] = h1[c];
                want_tail[b0 + (size_t)2 * C + c] = h2[c];
            }
        }

        Err ex;
        for (size_t i = 0; i < got_x.size(); i++)
            ex.add(got_x[i], ref_x[i]);
        char name[64];
        snprintf(name, sizeof(name), "m5n_conv_silu_par T %d %s", T, cs.tag);
        result(name, ex, 1e-5);
        CK(cudaFree(dx));
        CK(cudaFree(dw));
    }

    // The gq and gk tails, checkpoints, and untouched padding/buffers (gv's tail too) must match bit-for-bit
    auto got_tail = down(dtail, tail0.size());
    long bad_tail = 0;
    for (size_t i = 0; i < want_tail.size(); i++)
        bad_tail += got_tail[i] != want_tail[i];
    count("m5n_conv_silu_par tails+ckpts+untouched", bad_tail, (long)want_tail.size());

    CK(cudaFree(dtail));
    CK(cudaFree(dtmp));
    CK(cudaFree(dm));

    // 2. Single-tile exact (T = 64) and prefill-sized (T = 5398) single-segment check with GKW
    for (int TL : { 64, 5398 }) {
        auto h2 = make_unique<Meta>();
        Meta& m2 = *h2;
        meta_init(m2);
        m2.n2 = 0, m2.nc = 0, m2.nb = 1, m2.nseg = 1, m2.T = TL;
        m2.s0[0] = 0, m2.sn[0] = TL, m2.sslot[0] = 0, m2.sbuf[0] = 0, m2.ckpt[0] = -1, m2.poff[0] = 0;
        for (int i = 0; i < TL; i++)
            m2.pos[i] = i, m2.slot[i] = 0, m2.tseg[i] = 0;
        Meta* dm2 = alloc<Meta>(1);
        CK(cudaMemcpy(dm2, &m2, meta_bytes(m2), cudaMemcpyHostToDevice));
        const int C = GKW;
        auto x = randn((size_t)TL * C, 1.2), w = randn((size_t)C * 4, .4), tl = randn((size_t)3 * C, .5);
        float *dx = up(x), *dw = up(w), *dtl = up(tl), *dtmp2 = alloc<float>((size_t)TL * D);
        m5n_conv_silu_par(dx, dtl, (size_t)3 * C, dw, dtmp2, TL, C, dm2, 0);
        CK(cudaDeviceSynchronize());
        auto gx = down(dx, (size_t)TL * C), gtl = down(dtl, (size_t)3 * C);

        Err ex;
        for (int t : { 0, 1, 2, 3, 63, TL > 64 ? 64 : 32, TL > 64 ? 65 : 33, TL - 2, TL - 1 }) {
            for (int h = 0; h < C / GK; h++) {
                double buf[GK], ss = 0;
                for (int d = 0; d < GK; d++) {
                    const int c = h * GK + d;
                    auto raw = [&](int u) { return u < 0 ? tl[(size_t)(3 + u) * C + c] : x[(size_t)u * C + c]; };
                    const double o = (double)w[(size_t)c * 4] * raw(t - 3) + (double)w[(size_t)c * 4 + 1] * raw(t - 2) +
                                     (double)w[(size_t)c * 4 + 2] * raw(t - 1) + (double)w[(size_t)c * 4 + 3] * raw(t);
                    buf[d] = o * sig(o);
                    ss += buf[d] * buf[d];
                }
                const double sc = 1.0 / sqrt(ss + 1e-6);
                for (int d = 0; d < GK; d++)
                    ex.add(gx[(size_t)t * C + h * GK + d], buf[d] * sc);
            }
        }
        long bad_tl = 0;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < C; c++)
                bad_tl += gtl[(size_t)r * C + c] != x[(size_t)(TL - 3 + r) * C + c];
        char name[64];
        snprintf(name, sizeof(name), "m5n_conv_silu_par T %d GKW", TL);
        result(name, ex, 1e-5);
        snprintf(name, sizeof(name), "m5n_conv_silu_par T %d tail exact", TL);
        count(name, bad_tl, (long)(3 * C));
        CK(cudaFree(dx));
        CK(cudaFree(dw));
        CK(cudaFree(dtl));
        CK(cudaFree(dtmp2));
        CK(cudaFree(dm2));
    }
}

// ---- stress-test m5n_idx_score (non-multiple-of-32 nq=131, non-zero t0=17, boundary nq=16,
// multi-segment crossing inside one 32-query block, pos < ITOP skip, odd cap, and sentinel out-of-bounds check)

void idx_score_stress() {
    vector<Seq> sq(2);
    const int ctxs[2] = { 3072, 2200 };
    int npage = 0;
    for (int i = 0; i < 2; i++)
        npage += (ctxs[i] + KP - 1) / KP;
    vector<int> perm(npage + 4);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0, n = 0; i < 2; i++) {
        sq[i].ctx = ctxs[i];
        for (int p = 0; p < (ctxs[i] + KP - 1) / KP; p++)
            sq[i].pages.push_back(perm[n++]);
        sq[i].K = randn((size_t)ctxs[i] * AD);
        sq[i].V = randn((size_t)ctxs[i] * AD);
        sq[i].IK = randn((size_t)ctxs[i] * ID);
    }
    const size_t pool = perm.size() * M5N_PAGE;
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    Meta* dm = alloc<Meta>(1);
    float *dk = alloc<float>(MTX * AD), *dv = alloc<float>(MTX * AD), *dik = alloc<float>(MTX * ID);
    const int T = 160;
    auto iq = randn((size_t)T * IH * ID), iw = randu((size_t)T * IH, .05, 1);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < IH; h++)
            iw[t * IH + h] *= (t % 3 == 2 && h == 1 ? -1.f : 1.f) / sqrtf(512.f);
    // Include very small q values to exercise q_lo * 2048 scaling
    for (int d = 0; d < ID; d++)
        iq[17 * IH * ID + d] *= 1e-3f;
    float *diq = up(iq), *diw = up(iw);

    const float SENT = -777.25f;
    struct Case {
        const char* tag;
        int t0, nq, cap;
    };
    const Case cases[] = {
        { "nq131_cap3200", 17, 131, 3200 },
        { "nq16_cap3200", 0, 16, 3200 },
        { "nq35_oddcap", 80, 35, 3199 },
    };

    for (int kvt : { KV_F16, KV_BF16, KV_F32, KV_E4M3 }) {
        void* pages = alloc<uint8_t>(pool * kv_bytes(kvt));
        CK(cudaMemset(pages, 0xff, pool * kv_bytes(kvt)));
        for (int i = 0; i < 2; i++) {
            step_meta(m, sq, { { i, 0, sq[i].ctx } });
            CK(cudaMemcpy(dk, sq[i].K.data(), sq[i].K.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, sq[i].V.data(), sq[i].V.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dik, sq[i].IK.data(), sq[i].IK.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            m5n_kv_put(dk, dv, dik, pages, kvt, sq[i].ctx, dm, 0);
        }
        auto hp = down((uint8_t*)pages, pool * kv_bytes(kvt));
        vector<vector<float>> PI(2);
        for (int i = 0; i < 2; i++) {
            PI[i].resize((size_t)sq[i].ctx * ID);
            for (int p = 0; p < sq[i].ctx; p++) {
                const size_t pg = sq[i].pages[p / KP] * M5N_PAGE;
                for (int d = 0; d < ID; d++)
                    PI[i][(size_t)p * ID + d] = fget(hp.data(), pg + (size_t)KP * 2 * AD + (size_t)(p % KP) * ID + d, kvt);
            }
        }
        // Step with seg 0 (seq 0, p=2850..2944) and seg 1 (seq 1, p=2020..2084, crosses 2048 inside block!)
        step_meta(m, sq, { { 0, 2850, 95 }, { 1, 2020, 65 } });
        CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));

        Err esc;
        long oob = 0, oob_all = 0;
        for (const Case& c : cases) {
            vector<float> init((size_t)c.nq * c.cap, SENT);
            float* dsc = up(init);
            m5n_idx_score(diq, diw, pages, kvt, dsc, c.cap, c.t0, c.nq, dm, 0);
            auto sc = down(dsc, init.size());
            for (int qi = 0; qi < c.nq; qi++) {
                const int t = c.t0 + qi, p = m.pos[t];
                if (p < NSEL) {
                    for (int j = 0; j < c.cap; j++, oob_all++)
                        oob += sc[(size_t)qi * c.cap + j] != SENT;
                    continue;
                }
                const float* ik = PI[m.slot[t]].data();
                for (int j = 0; j <= p; j++) {
                    double ref = 0;
                    for (int h = 0; h < IH; h++) {
                        double dot = 0;
                        for (int d = 0; d < ID; d++)
                            dot += (double)iq[((size_t)t * IH + h) * ID + d] * ik[(size_t)j * ID + d];
                        ref += iw[t * IH + h] * std::max(dot, 0.);
                    }
                    esc.add(sc[(size_t)qi * c.cap + j], ref);
                }
                for (int j = p + 1; j < c.cap; j++, oob_all++)
                    oob += sc[(size_t)qi * c.cap + j] != SENT;
            }
            CK(cudaFree(dsc));
        }
        char name[96];
        snprintf(name, sizeof(name), "m5n_idx_score stress, KV format %d", kvt);
        result(name, esc, kvt == KV_F32 ? 1e-3 : 2e-6);
        snprintf(name, sizeof(name), "m5n_idx_score untouched, KV format %d", kvt);
        count(name, oob, oob_all);
        CK(cudaFree(pages));
    }
    CK(cudaFree(dm));
    CK(cudaFree(dk));
    CK(cudaFree(dv));
    CK(cudaFree(dik));
    CK(cudaFree(diq));
    CK(cudaFree(diw));
}

int main() {
    residual();
    gate_norm();
    layernorm();
    gdp();
    attention();
    ffn();
    quant_fusions();
    gemvf2();
    gdp_fused();
    gdp_wy();
    conv_silu_par();
    idx_score_stress();
    CK(cudaDeviceSynchronize());
    printf("failures: %d\n", failures);
    return failures != 0;
}
