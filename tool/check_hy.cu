// Checks the kernels of Hy4.1 Flash (rt/hy.cu) against plain CPU versions on random data: hyper-connections, rotary
// embedding, rings, pooled index keys, the indexer's scores and picks, attention (window, sparse, the drafter's), Engram,
// routing, the drafter's fusion and picks. Prints an error a check; the last line counts the failures (tool/checks.bat).
#include "../rt/hy_ops.h"
#include "../model/hy-4.1-flash.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>
#include <cuda_fp16.h>
using std::vector;

#define CK(x) \
    if (cudaError_t e_ = (x)) { \
        printf("%s: %s\n", #x, cudaGetErrorString(e_)); \
        exit(1); \
    }

namespace hy {

static std::mt19937 rng(7);
static int failures = 0;
static const cudaStream_t st = nullptr;

static vector<float> rnd(size_t n, float s = 1) {
    std::normal_distribution<float> d(0, s);
    vector<float> v(n);
    for (float& x : v)
        x = d(rng);
    return v;
}

template <class T> static T* up(const vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T) + 16));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <class T> static vector<T> down(const T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static void result(const char* name, const vector<float>& got, const vector<double>& want, double tol) {
    double err = 0, ref = 1e-30;
    for (size_t i = 0; i < want.size(); i++) {
        err = std::max(err, std::isfinite(got[i]) ? fabs(got[i] - want[i]) : INFINITY);
        ref = std::max(ref, fabs(want[i]));
    }
    const bool ok = err / ref <= tol;
    failures += !ok;
    printf("%-34s %.2e %s\n", name, err / ref, ok ? "ok" : "FAILED");
}

static void result(const char* name, const vector<int>& got, const vector<int>& want) {
    int bad = 0;
    for (size_t i = 0; i < want.size(); i++)
        bad += got[i] != want[i];
    failures += bad != 0;
    printf("%-34s %d wrong %s\n", name, bad, bad ? "FAILED" : "ok");
}

static double sigm(double x) { return 1 / (1 + std::exp(-x)); }
static double rms(const float* x, int n, double eps) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += (double)x[i] * x[i];
    return std::sqrt(s / n + eps);
}

static int axis_of(int i) { return i < 30 ? i % 3 : 0; }

static void rope_ref(double* v, const int* rp, const float* fr) {   // 64 dims
    for (int i = 0; i < 32; i++) {
        const double a = rp[axis_of(i)] * (double)fr[i], x = v[2 * i], y = v[2 * i + 1];
        v[2 * i] = x * cos(a) - y * sin(a);
        v[2 * i + 1] = y * cos(a) + x * sin(a);
    }
}

// one segment of T tokens from position p0 in slot 1, its pages out of order
static std::unique_ptr<Meta> meta(int T, int p0, int npage) {
    auto m = std::make_unique<Meta>();
    memset(m.get(), 0, offsetof(Meta, page));
    m->T = T;
    m->nseg = 1;
    m->sn[0] = T;
    for (int t = 0; t < T; t++) {
        m->pos[t] = p0 + t;
        m->slot[t] = 1;
        m->rp[t][0] = p0 + t;
        m->rp[t][1] = p0 + t + 3 * (t % 5);
        m->rp[t][2] = p0 + t + 2 * (t % 7);
    }
    m->npages = npage;
    for (int i = 0; i < npage; i++)
        m->page[i] = npage - 1 - i;
    return m;
}

static Meta* upm(const Meta& m) {
    Meta* p;
    CK(cudaMalloc(&p, sizeof(Meta)));
    CK(cudaMemcpy(p, &m, meta_bytes(m), cudaMemcpyHostToDevice));
    return p;
}

static vector<float> freqs(double base) {
    vector<float> f(32);
    for (int i = 0; i < 32; i++)
        f[i] = (float)std::pow(base, -2.0 * i / 64);
    return f;
}

static void hyper() {
    const int T = 5;
    auto R = rnd((size_t)T * DR), raw = rnd(T * MIX, 30), w = rnd(D), base = rnd(MIX), sc = rnd(2), y = rnd(T * D), ys = rnd(T * D);
    float *dR = up(R), *mix = up(rnd(T * MIX)), *out = up(rnd(T * D));
    hy_hc_in(up(raw), dR, up(sc), up(base), up(w), 1e-5f, 1e-6f, 2, true, mix, out, T, st);
    vector<double> wm(T * MIX), wo(T * D), wr((size_t)T * DR);
    for (int t = 0; t < T; t++) {
        const double r = rms(&R[(size_t)t * DR], DR, 1e-5);
        for (int c = 0; c < NB; c++) {
            wm[t * MIX + c] = sigm(raw[t * MIX + c] / r * sc[0] + base[c]) + 1e-6;
            wm[t * MIX + NB + c] = 2 * sigm(raw[t * MIX + NB + c] / r * sc[1] + base[NB + c]) + 1e-6;
        }
        vector<float> z(D);
        for (int i = 0; i < D; i++) {
            double s = 0;
            for (int c = 0; c < NB; c++)
                s += wm[t * MIX + c] * R[(size_t)t * DR + c * D + i];
            z[i] = (float)s;
        }
        const double q = rms(z.data(), D, 1e-5);
        for (int i = 0; i < D; i++) {
            wo[t * D + i] = z[i] / q * w[i];
            z[i] = y[t * D + i] + ys[t * D + i];
        }
        const double qy = rms(z.data(), D, 1e-5);
        for (int c = 0; c < NB; c++)
            for (int i = 0; i < D; i++)
                wr[(size_t)t * DR + c * D + i] = R[(size_t)t * DR + c * D + i] + wm[t * MIX + NB + c] * z[i] / qy * w[i];
    }
    result("hyper-connection coefficients", down(mix, T * MIX), wm, 1e-5);
    result("hyper-connection read", down(out, T * D), wo, 1e-5);
    hy_hc_post(dR, up(y), up(ys), mix, up(w), 1e-5f, T, st);
    result("hyper-connection write", down(dR, (size_t)T * DR), wr, 1e-5);
}

static void headmm() {
    const int T = 3, H = 32;
    for (int K : { 192, 512 }) {
        const int N = K == 192 ? 512 : 256, xh = K == 192 ? 256 : 512, yh = K == 192 ? 576 : 256;
        auto W = rnd((size_t)H * N * K), x = rnd((size_t)T * H * xh);
        vector<uint16_t> b(W.size());
        for (size_t i = 0; i < W.size(); i++) {
            uint32_t u;
            memcpy(&u, &W[i], 4);
            b[i] = u >> 16;
            u = (uint32_t)b[i] << 16;
            memcpy(&W[i], &u, 4);
        }
        float* y = up(vector<float>((size_t)T * H * yh));
        hy_headmm(up(b), up(x), xh, y, yh, H, N, K, T, st);
        vector<double> want((size_t)T * H * yh);
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++)
                for (int n = 0; n < N; n++)
                    for (int k = 0; k < K; k++)
                        want[((size_t)t * H + h) * yh + n] += (double)W[((size_t)h * N + n) * K + k] * x[((size_t)t * H + h) * xh + k];
        result(K == 192 ? "per-head GEMV, K 192" : "per-head GEMV, K 512", down(y, want.size()), want, 1e-5);
    }
}

static void rope() {
    const int T = 9, H = 32;
    auto m = meta(T, 1000, 9);
    auto x = rnd((size_t)T * H * 256), f = freqs(1e4);
    float* d = up(x);
    hy_rope(d, T, H, 256, H * 256, up(f), upm(*m), st);
    vector<double> want(x.begin(), x.end());
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++)
            rope_ref(&want[((size_t)t * H + h) * 256 + 192], m->rp[t], f.data());
    result("rotary embedding", down(d, x.size()), want, 2e-5);
}

// the pools, the indexer and both attentions over a context of P earlier tokens and a step of T
static void attention(int P, int T, int kvt) {
    const int N = P + T, np = (N + KP - 1) / KP, H = 32;
    const float eps = 1e-5f;
    printf("-- context %d, step %d, KV format %d\n", P, T, kvt);
    auto kv = rnd((size_t)N * AK, 0.5f), val = rnd((size_t)N * ID), gt = rnd((size_t)N * ID), ape = rnd(POOL * ID), w = rnd(ID), f = freqs(1e7);
    const size_t kb = kv_bytes(kvt), sR = (size_t)HY_RING * AK, sP = (size_t)HY_RING * 2 * ID;
    void* pages = up(vector<uint8_t>(np * HY_PAGE * kb));
    uint8_t *ring = up(vector<uint8_t>(2 * sR * kb)), *pr = up(vector<uint8_t>(2 * sP * kb));
    int* rpr = up(vector<int>(2 * HY_RING * 3));
    float *dape = up(ape), *dw = up(w), *df = up(f);

    vector<int> rp(N * 3);
    std::unique_ptr<Meta> m;
    Meta* dm = nullptr;
    for (int a = 0; a < N;) {   // in steps as the engine's; the last one is the T tokens
        const int n = a < P ? std::min(P - a, 510) : T;
        m = meta(n, a, np);
        dm = upm(*m);
        for (int t = 0; t < n; t++)
            memcpy(&rp[(a + t) * 3], m->rp[t], 12);
        hy_kv_put(up(vector<float>(&kv[(size_t)a * AK], &kv[(size_t)a * AK] + (size_t)n * AK)), pages, kvt, n, dm, st);
        hy_ring_put(up(vector<float>(&kv[(size_t)a * AK], &kv[(size_t)a * AK] + (size_t)n * AK)), AK, ring, sR, kvt, n, dm, st);
        hy_ring_put(up(vector<float>(&val[(size_t)a * ID], &val[(size_t)a * ID] + (size_t)n * ID)), ID, pr, sP, kvt, n, dm, st);
        hy_ring_put(up(vector<float>(&gt[(size_t)a * ID], &gt[(size_t)a * ID] + (size_t)n * ID)), ID, pr + (size_t)HY_RING * ID * kb, sP, kvt, n, dm, st);
        hy_pos_put(rpr, n, dm, st);
        hy_pool(pr, sP, rpr, dape, dw, eps, df, pages, kvt, n, dm, st);
        a += n;
    }

    // pooled keys
    const int npool = N / POOL;
    vector<double> pk((size_t)npool * ID);
    for (int j = 0; j < npool; j++) {
        vector<float> z(ID);
        for (int d = 0; d < ID; d++) {
            double s = 0, a = 0;
            for (int i = 0; i < POOL; i++) {
                const double e = std::exp((double)gt[(size_t)(j * POOL + i) * ID + d] + ape[i * ID + d]);
                s += e;
                a += e * val[(size_t)(j * POOL + i) * ID + d];
            }
            z[d] = (float)(a / s);
        }
        const double r = rms(z.data(), ID, eps);
        for (int d = 0; d < ID; d++)
            pk[(size_t)j * ID + d] = z[d] / r * w[d];
        rope_ref(&pk[(size_t)j * ID + 64], &rp[j * POOL * 3], f.data());
    }
    auto raw = down((uint8_t*)pages, np * HY_PAGE * kb);
    vector<float> got((size_t)npool * ID);
    for (int j = 0; j < npool; j++)
        for (int d = 0; d < ID; d++) {
            const size_t e = m->page[j * POOL / KP] * HY_PAGE + (size_t)KP * AK + (size_t)(j % (KP / POOL)) * ID + d;
            got[(size_t)j * ID + d] = kvt == KV_F32 ? ((float*)raw.data())[e] : __half2float(((__half*)raw.data())[e]);
        }
    const double tol = kvt == KV_F32 ? 2e-4 : 2e-3;
    result("pooled index keys", got, pk, tol);

    // the indexer, from the keys as stored
    const int cap = np * KP / POOL;
    auto iq = rnd((size_t)T * IH * ID), iw = rnd(T * IH);
    vector<int> want(T * ITOP), sel(T * ITOP);
    float *sc = up(vector<float>((size_t)16 * cap)), *diq = up(iq), *diw = up(iw);
    int* dsel = up(sel);
    int nsp = 0;
    vector<double> ws;
    vector<float> gs;
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nq = std::min(16, T - t0);
        hy_idx_score(diq, diw, pages, kvt, sc, cap, t0, nq, dm, st);
        hy_idx_top(sc, cap, dsel, t0, nq, dm, st);
        auto s = down(sc, (size_t)nq * cap);
        for (int q = 0; q < nq; q++) {
            const int t = t0 + q, vis = (P + t) / POOL;
            if (vis <= ITOP)
                continue;
            nsp++;
            for (int j = 0; j < vis; j++) {
                double a = 0;
                for (int h = 0; h < IH; h++) {
                    double dot = 0;
                    for (int d = 0; d < ID; d++)
                        dot += (double)iq[((size_t)t * IH + h) * ID + d] * got[(size_t)j * ID + d];
                    a += std::max(dot, 0.0) * iw[t * IH + h];
                }
                ws.push_back(a / std::sqrt((double)IH * ID));
                gs.push_back(s[(size_t)q * cap + j]);
            }
            vector<int> o(vis);
            std::iota(o.begin(), o.end(), 0);
            const float* r = &s[(size_t)q * cap];
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return r[a] > r[b]; });
            std::sort(o.begin(), o.begin() + ITOP);
            std::copy(o.begin(), o.begin() + ITOP, &want[t * ITOP]);
        }
    }
    sel = down(dsel, sel.size());
    if (nsp) {
        result("indexer scores", gs, ws, 2e-5);
        result("indexer picks", sel, want);
    }

    // attention: q over a list of keys
    auto qa = rnd((size_t)T * AHW * AK, 1.5f), sink = rnd(AHW);
    float *dq = up(qa), *ds = up(sink), *part = up(vector<float>(HY_PART)), *o = up(vector<float>((size_t)T * AHW * AD));
    auto ref = [&](int Hn, int t, const vector<const float*>& keys, double* out) {
        for (int h = 0; h < Hn; h++) {
            const float* q = &qa[((size_t)t * Hn + h) * AK];
            vector<double> s(keys.size());
            double mx = sink[h];
            for (size_t k = 0; k < keys.size(); k++) {
                double d = 0;
                for (int i = 0; i < AK; i++)
                    d += (double)q[i] * keys[k][i];
                mx = std::max(mx, s[k] = d / 16);
            }
            double l = std::exp(sink[h] - mx);
            for (int i = 0; i < AD; i++)
                out[h * AD + i] = 0;
            for (size_t k = 0; k < keys.size(); k++) {
                const double e = std::exp(s[k] - mx);
                l += e;
                for (int i = 0; i < AD; i++)
                    out[h * AD + i] += e * keys[k][i];
            }
            for (int i = 0; i < AD; i++)
                out[h * AD + i] /= l;
        }
    };
    auto row = [&](int p) { return (const float*)&kv[(size_t)p * AK]; };
    auto sparse = [&](int t) {   // the keys token t sees in a sparse layer
        const int p = P + t, own = p / POOL;
        vector<const float*> k;
        if (own <= ITOP) {
            for (int i = 0; i <= p; i++)
                k.push_back(row(i));
        } else {
            for (int j = 0; j < ITOP; j++)
                for (int i = 0; i < POOL; i++)
                    k.push_back(row(sel[t * ITOP + j] * POOL + i));
            for (int i = own * POOL; i <= p; i++)
                k.push_back(row(i));
        }
        return k;
    };
    const double atol = 4e-3;   // f16 keys and probabilities

    hy_attn(dq, AHW, ring, sR, nullptr, nullptr, kvt, ds, o, part, T, dm, st);
    vector<double> a((size_t)T * AHW * AD);
    for (int t = 0; t < T; t++) {
        vector<const float*> k;
        for (int p = std::max(0, P + t - WIN + 1); p <= P + t; p++)
            k.push_back(row(p));
        ref(AHW, t, k, &a[(size_t)t * AHW * AD]);
    }
    result("window attention", down(o, a.size()), a, atol);

    hy_attn(dq, H, nullptr, 0, pages, dsel, kvt, ds, o, part, T, dm, st);
    a.assign((size_t)T * H * AD, 0);
    for (int t = 0; t < T; t++)
        ref(H, t, sparse(t), &a[(size_t)t * H * AD]);
    result("sparse attention", down(o, a.size()), a, atol);

    // the drafter's rows, after the step's token src
    if (T < HY_DS)
        return;
    const int src = T / 2;
    auto md = meta(HY_DS, P + src + 1, np);
    md->s0[0] = src;
    auto dk = rnd((size_t)HY_DS * AK, 0.5f);
    hy_attn(dq, H, nullptr, 0, pages, dsel, kvt, ds, o, part, HY_DS, upm(*md), st, up(dk));
    a.assign((size_t)HY_DS * H * AD, 0);
    for (int t = 0; t < HY_DS; t++) {
        auto k = sparse(src);
        for (int i = 0; i <= t; i++)
            k.push_back(&dk[(size_t)i * AK]);
        ref(H, t, k, &a[(size_t)t * H * AD]);
    }
    result("the drafter's attention", down(o, a.size()), a, atol);
}

static void engram() {
    const int T = 3;
    const double eps = 1.1920929e-7;
    auto e = rnd(T * NGH * ED), w = rnd(NGH * ED), R = rnd((size_t)T * DR), kv = rnd((size_t)T * (NB + 1) * D), b = rnd((NB + 1) * D), g = rnd(NB * D),
         gamma = rnd(D), hs = rnd(NB * D);
    std::fill(&e[NGH * ED], &e[2 * NGH * ED], 0.f);   // an image token
    float *de = up(e), *dR = up(R);
    hy_engram_rows(de, up(w), (float)eps, T, st);
    vector<double> we(e.size()), wR(R.begin(), R.end());
    for (int r = 0; r < T * NGH; r++)
        for (int i = 0; i < ED; i++)
            we[r * ED + i] = e[r * ED + i] / rms(&e[r * ED], ED, eps) * w[r % NGH * ED + i];
    result("Engram rows", down(de, e.size()), we, 1e-5);
    hy_engram(dR, de, up(kv), up(b), up(g), up(gamma), up(hs), (float)eps, T, st);
    for (int t : { 0, 2 }) {
        vector<float> k((NB + 1) * D);
        for (int i = 0; i < (NB + 1) * D; i++)
            k[i] = kv[(size_t)t * (NB + 1) * D + i] + b[i];
        const double rv = rms(&k[NB * D], D, eps);
        for (int c = 0; c < NB; c++) {
            const float* r = &R[(size_t)t * DR + c * D];
            double dot = 0;
            for (int i = 0; i < D; i++)
                dot += (double)r[i] * k[c * D + i] * g[c * D + i];
            dot /= rms(r, D, eps) * rms(&k[c * D], D, eps) * std::sqrt((double)D);
            const double gate = sigm((dot < 0 ? -1 : 1) * std::sqrt(std::max(fabs(dot), 1e-6)));
            for (int i = 0; i < D; i++)
                wR[(size_t)t * DR + c * D + i] += k[NB * D + i] / rv * gamma[i] * (gate + hs[c * D + i]);
        }
    }
    result("Engram", down(dR, R.size()), wR, 1e-5);
}

static void route() {
    const int T = 70;
    auto lg = rnd(T * NE), b = rnd(NE, 0.1f);
    vector<int> slot(NE, -1);
    for (int i = 0; i < NE; i += 3)
        slot[i] = i / 3;
    const size_t A = T * TOPK;
    int *ids = up(vector<int>(A)), *ng = up(vector<int>(1)), *gs = up(vector<int>(NE)), *off = up(vector<int>(NE + 1)), *rows = up(vector<int>(A)),
        *pos = up(vector<int>(A)), *nm = up(vector<int>(1));
    float* wts = up(vector<float>(A));
    hy_route(up(lg), up(b), 3.998f, T, ids, wts, up(slot), ng, gs, off, rows, pos, nm, st);
    vector<int> wi(A);
    vector<double> ww(A);
    int miss = 0;
    for (int t = 0; t < T; t++) {
        vector<int> o(NE);
        std::iota(o.begin(), o.end(), 0);
        auto key = [&](int e) { return sigm(lg[t * NE + e]) + b[e]; };
        std::partial_sort(o.begin(), o.begin() + TOPK, o.end(), [&](int x, int y) { return key(x) > key(y); });
        double s = 0;
        for (int k = 0; k < TOPK; k++)
            s += sigm(lg[t * NE + o[k]]);
        for (int k = 0; k < TOPK; k++) {
            wi[t * TOPK + k] = o[k];
            ww[t * TOPK + k] = sigm(lg[t * NE + o[k]]) / s * 3.998;
            miss += slot[o[k]] < 0;
        }
    }
    result("experts", down(ids, A), wi);
    result("expert weights", down(wts, A), ww, 1e-5);
    result("missed experts", down(nm, 1), { miss });

    // the plan: each resident assignment's row holds its token, in its expert's group
    auto p = down(pos, A), r = down(rows, A), o = down(off, NE + 1), g = down(gs, NE);
    const int n = down(ng, 1)[0];
    int bad = o[n] != (int)A - miss;
    for (int i = 0; i < (int)A; i++) {
        if (slot[wi[i]] < 0) {
            bad += p[i] != -1;
            continue;
        }
        const int k = (int)(std::upper_bound(o.begin(), o.begin() + n + 1, p[i]) - o.begin()) - 1;
        bad += p[i] < 0 || r[p[i]] != i / TOPK || g[k] != slot[wi[i]];
    }
    result("experts' plan", vector<int>{ bad }, { 0 });

    auto yd = rnd(A * DL), yr = rnd(T * DL);
    float* z = up(vector<float>(T * DL));
    hy_moe_sum(up(yd), pos, wts, up(yr), nm, z, T, st);
    vector<double> wz(yr.begin(), yr.end());
    for (int i = 0; i < (int)A; i++)
        for (int d = 0; d < DL && p[i] >= 0; d++)
            wz[(size_t)(i / TOPK) * DL + d] += ww[i] * yd[(size_t)p[i] * DL + d];
    result("experts' sum", down(z, wz.size()), wz, 1e-5);
}

static void drafter() {
    const int n = 2, T = n * HY_DS, nv = 4096;
    auto x = rnd(T * D), xh = rnd(5 * D), en = rnd(D), hn = rnd(D), fused = rnd(n * D), g = rnd(3 * D);
    const vector<int> row = { 4, 1 };
    float *dx = up(x), *out = up(vector<float>(n * 2 * D)), *dg = up(g);
    hy_fuse_in(dx, up(xh), up(row), up(en), up(hn), 1e-5f, out, n, st);
    vector<double> w(n * 2 * D), wx(x.begin(), x.end());
    for (int s = 0; s < n; s++)
        for (int i = 0; i < D; i++) {
            w[s * 2 * D + i] = x[(size_t)s * HY_DS * D + i] / rms(&x[(size_t)s * HY_DS * D], D, 1e-5) * en[i];
            w[s * 2 * D + D + i] = xh[row[s] * D + i] / rms(&xh[row[s] * D], D, 1e-5) * hn[i];
            for (int k = 0; k < 3; k++)
                wx[(size_t)(s * HY_DS + k) * D + i] += g[k * D + i] * fused[s * D + i];
        }
    result("the drafter's fusion input", down(out, w.size()), w, 1e-5);
    hy_fuse_add(dx, up(fused), dg, dg + D, dg + 2 * D, n, st);
    result("the drafter's fusion", down(dx, x.size()), wx, 1e-5);

    auto lo = rnd(T * nv), de = rnd(n * nv), low = rnd(n * DLR), cw = rnd(D + DLR, 0.01f), cb = rnd(1);
    vector<int> did(n * (HY_DS + 1), 3), wd = did;
    vector<double> wc(n);
    int* dd = up(did);
    float* conf = up(vector<float>(T));
    hy_lc_pick(up(lo), up(de), nv, up(x), up(low), up(cw), up(cb), 2, dd, conf, n, st);
    auto c = down(conf, T);
    vector<float> gc(n);
    for (int s = 0; s < n; s++) {
        int b = 0;
        for (int i = 1; i < nv; i++)
            if (lo[(s * HY_DS + 2) * nv + i] + de[s * nv + i] > lo[(s * HY_DS + 2) * nv + b] + de[s * nv + b])
                b = i;
        wd[s * (HY_DS + 1) + 3] = b;
        double a = cb[0];
        for (int i = 0; i < D; i++)
            a += (double)x[(size_t)(s * HY_DS + 2) * D + i] * cw[i];
        for (int i = 0; i < DLR; i++)
            a += (double)low[s * DLR + i] * cw[D + i];
        wc[s] = sigm(a);
        gc[s] = c[s * HY_DS + 2];
    }
    result("the drafter's picks", down(dd, did.size()), wd);
    result("the drafter's confidences", gc, wc, 1e-5);
}

static void mass() {
    const int n = 120832, rows = 3;
    auto x = rnd((size_t)rows * n, 3);
    const vector<float> temp{ 0.9f, 1.f, 0.3f };
    x[2 * n + 5] = -INFINITY;
    x[n + 7] = 40;
    double *part, *z;
    CK(cudaMalloc(&part, rows * HY_ZB * 16));
    CK(cudaMalloc(&z, rows * 8));
    hy_mass(up(x), rows, n, up(temp), part, z, st);
    const auto got = down(z, rows);
    double err = 0;
    for (int r = 0; r < rows; r++) {
        const float* p = &x[(size_t)r * n];
        const double best = *std::max_element(p, p + n);
        double s = 0;
        for (int i = 0; i < n; i++)
            s += std::exp((p[i] - best) / temp[r]);
        err = std::max(err, fabs(got[r] / s - 1));
    }
    failures += !(err < 1e-6);
    printf("%-34s %.2e %s\n", "the rows' probability mass", err, err < 1e-6 ? "ok" : "FAILED");
}

static void all() {
    mass();
    hyper();
    headmm();
    rope();
    engram();
    route();
    drafter();
    attention(0, 90, KV_F32);        // inside one window, every key split
    attention(700, 9, KV_F16);       // past the window, all pools seen
    attention(2040, 20, KV_F16);     // across the switch to 511 pools (2048 tokens)
    attention(3001, 200, KV_F32);    // sparse, unaligned pools
    attention(3999, 1, KV_F16);      // a decode step
}

}   // namespace hy

int main() {
    hy::all();
    CK(cudaDeviceSynchronize());
    printf("failures: %d\n", hy::failures);
    return hy::failures != 0;
}
