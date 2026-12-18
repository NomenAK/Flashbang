// Standalone GPU check of op_gdn (rt/ops.cu): the chunked path of long steps (k_gdnc) and the token loop (k_gdn) against a
// host version in double, on random inputs with realistic decays, for the three state formats; then both paths' times.
// Errors are the largest absolute difference, and that over the largest reference value.
#include "../rt/ops.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

constexpr int GK = 16, GD = 128;
int failures = 0;
std::mt19937 rng(1);

double nrm(double s = 1) {
    return std::normal_distribution<double>(0, s)(rng);
}
double uni(double a, double b) {
    return std::uniform_real_distribution<double>(a, b)(rng);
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

struct Err {
    double abs = 0, ref = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::isnan(got) ? INFINITY : fabs(got - want));
        ref = std::max(ref, fabs(want));
    }
    double rel() const { return abs / std::max(ref, 1e-30); }
};

void result(const char* name, const Err& e, double tol) {
    const bool ok = e.rel() <= tol;
    printf("%-58s max abs %.3e  rel %.3e  (tol %.0e) %s\n", name, e.abs, e.rel(), tol, ok ? "ok" : "FAIL");
    failures += !ok;
}
void count(const char* name, long bad, long of) {
    printf("%-58s %ld of %ld differ %s\n", name, bad, of, bad ? "FAIL" : "ok");
    failures += bad != 0;
}

// state formats (0 f32, 1 f16, 2 bf16) on the host
void fput(void* p, size_t i, int f, float v) {
    if (f == 1)
        ((__half*)p)[i] = __float2half(v);
    else if (f == 2)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else
        ((float*)p)[i] = v;
}
float fget(const void* p, size_t i, int f) {
    return f == 1 ? __half2float(((const __half*)p)[i]) : f == 2 ? __bfloat162float(((const __nv_bfloat16*)p)[i]) : ((const float*)p)[i];
}

struct Seg {
    int slot, n, sbuf, ckpt;
};

// a step: its segments over slots (the first n2 with more than one buffer: nc of them nb), gv v heads
struct Step {
    const char* name;
    int gv, nslot, n2, nc, nb;
    vector<Seg> segs;
};

// a step's inputs, Meta and the host reference: y and every state buffer after the step (exact: untouched)
struct Case {
    int T, QKV, nbuf;
    size_t SS, stride;
    unique_ptr<Meta> m = make_unique<Meta>();
    vector<float> qkv, b, a, A, dtb, S0;
    vector<double> y, want;
    vector<char> exact;
};

void make(const Step& st, Case& c, bool ref = true) {
    Meta& m = *c.m;
    meta_init(m);
    m.n2 = st.n2, m.nc = st.nc, m.nb = st.nb, m.nseg = (int)st.segs.size(), m.T = 0;
    for (int s = 0; s < m.nseg; s++) {
        const Seg& g = st.segs[s];
        m.s0[s] = m.T, m.sn[s] = g.n, m.sslot[s] = g.slot, m.sbuf[s] = g.sbuf, m.ckpt[s] = g.ckpt, m.poff[s] = 0;
        for (int i = 0; i < g.n; i++, m.T++)
            m.pos[m.T] = 100 + i, m.slot[m.T] = g.slot, m.tseg[m.T] = s;
    }
    const int T = c.T = m.T, gv = st.gv, QKV = c.QKV = 2 * GK * GD + gv * GD;
    c.nbuf = (int)sbuf_first(st.nslot, st.n2, st.nc, st.nb);
    c.SS = (size_t)gv * GD * GD, c.stride = c.SS + 64;

    // q and k unit vectors, v; the gates: per head A, dt bias; per token a decay alpha in [0.9, 1] or (1 in 12) in
    // [0.001, 0.5], a few in softplus's linear range (alpha small), beta = sigmoid(b)
    c.qkv.resize((size_t)T * QKV);
    for (int t = 0; t < T; t++)
        for (int hh = 0; hh < 2 * GK + gv; hh++) {
            float* r = &c.qkv[(size_t)t * QKV + hh * GD];
            double ss = 0;
            for (int i = 0; i < GD; i++) {
                r[i] = (float)nrm();
                ss += (double)r[i] * r[i];
            }
            if (hh < 2 * GK)
                for (int i = 0; i < GD; i++)
                    r[i] = (float)(r[i] / sqrt(ss));
        }
    c.A.resize(gv), c.dtb.resize(gv), c.a.resize((size_t)T * gv), c.b.resize((size_t)T * gv);
    for (int h = 0; h < gv; h++)
        c.A[h] = (float)-exp(uni(-2.5, 0.5)), c.dtb[h] = (float)uni(-1, 1);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < gv; h++) {
            const double alpha = rng() % 12 ? uni(0.9, 1) : uni(0.001, 0.5), sp = log(alpha) / c.A[h];
            c.a[(size_t)t * gv + h] = rng() % 200 ? (float)(log(expm1(sp)) - c.dtb[h]) : 25.f;
            c.b[(size_t)t * gv + h] = (float)nrm(1.5);
        }

    // the state: bf16 values (and zeros) that f16 holds too, so all three formats start alike
    c.S0.resize(c.nbuf * c.stride);
    for (auto& x : c.S0) {
        x = __bfloat162float(__float2bfloat16((float)nrm(0.5)));
        if (fabs(x) < 1e-4)
            x = 0;
    }

    if (!ref)
        return;
    c.want.assign(c.S0.begin(), c.S0.end());
    c.exact.assign(c.want.size(), 1);
    c.y.assign((size_t)T * gv * GD, 0);
    vector<double> St(c.SS), sp(GD);
    for (int s = 0; s < m.nseg; s++) {
        const Seg& g = st.segs[s];
        const int cnt = sbuf_count(g.slot, st.n2, st.nc, st.nb);
        const size_t first = sbuf_first(g.slot, st.n2, st.nc, st.nb);
        auto buf = [&](int ahead) { return (first + (g.sbuf + ahead) % cnt) * c.stride; };
        for (size_t i = 0; i < c.SS; i++)
            St[i] = c.want[buf(0) + i];
        for (int t = m.s0[s]; t < m.s0[s] + g.n; t++) {
            for (int h = 0; h < gv; h++) {
                double* M = &St[(size_t)h * GD * GD];   // [k][v]
                const float *q = &c.qkv[(size_t)t * QKV + h % GK * GD], *k = q + GK * GD, *v = &c.qkv[(size_t)t * QKV + 2 * GK * GD + h * GD];
                const double xa = (double)c.a[(size_t)t * gv + h] + c.dtb[h], beta = 1 / (1 + exp(-(double)c.b[(size_t)t * gv + h]));
                const double alpha = exp(c.A[h] * (xa > 20 ? xa : log1p(exp(xa))));
                for (int j = 0; j < GD; j++) {
                    double mem = 0;
                    for (int i = 0; i < GD; i++)
                        mem += M[i * GD + j] * k[i];
                    const double e = (v[j] - mem * alpha) * beta;
                    double o = 0;
                    for (int i = 0; i < GD; i++) {
                        M[i * GD + j] = M[i * GD + j] * alpha + k[i] * e;
                        o += M[i * GD + j] * q[i];
                    }
                    c.y[(size_t)t * gv * GD + h * GD + j] = o / sqrt((double)GD);
                }
            }

            const int kq = t - m.s0[s] - g.ckpt;
            const bool last = t == m.s0[s] + g.n - 1;
            if (last || (g.ckpt >= 0 && kq >= 0))
                for (size_t i = 0; i < c.SS; i++) {
                    const size_t x = buf(last ? 0 : kq + 1) + i;
                    c.want[x] = St[i];
                    c.exact[x] = 0;
                }
        }
    }
}

// op_gdn on the case in state format f, chunked (gdn_chunk_t as set) or not: its errors
void run(const Step& st, const Case& c, int f, bool chunked) {
    const int T = c.T, gv = st.gv;
    float *dqkv = up(c.qkv), *db = up(c.b), *da = up(c.a), *dA = up(c.A), *ddt = up(c.dtb), *dy = alloc<float>((size_t)T * gv * GD);
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, c.m.get(), meta_bytes(*c.m), cudaMemcpyHostToDevice));
    const int fb = f ? 2 : 4;
    vector<uint8_t> hs(c.S0.size() * fb);
    for (size_t i = 0; i < c.S0.size(); i++)
        fput(hs.data(), i, f, c.S0[i]);
    void* dS = up(hs);

    const int keep = gdn_chunk_t;
    if (!chunked)
        gdn_chunk_t = INT_MAX;
    op_gdn(dqkv, db, da, dA, ddt, dS, f, c.stride, dy, gv, T, dm, 0);
    gdn_chunk_t = keep;
    CK(cudaDeviceSynchronize());
    auto y = down(dy, (size_t)T * gv * GD);
    auto hs1 = down((uint8_t*)dS, hs.size());

    Err ey, es;
    for (size_t i = 0; i < y.size(); i++)
        ey.add(y[i], c.y[i]);
    long changed = 0;
    for (size_t i = 0; i < c.want.size(); i++) {
        const double got = fget(hs1.data(), i, f);
        if (c.exact[i])
            changed += got != c.want[i];
        else
            es.add(got, c.want[i]);
    }

    char name[128];
    const char* path = chunked ? "chunked" : "k_gdn";
    snprintf(name, sizeof(name), "%s, %s: y, state format %d", st.name, path, f);
    result(name, ey, 2e-5);
    snprintf(name, sizeof(name), "%s, %s: state and checkpoints, format %d", st.name, path, f);
    result(name, es, f == 0 ? 2e-5 : f == 1 ? 1e-3 : 8e-3);
    snprintf(name, sizeof(name), "%s, %s: untouched state, format %d", st.name, path, f);
    count(name, changed, (long)c.want.size());
    for (void* p : { (void*)dqkv, (void*)db, (void*)da, (void*)dA, (void*)ddt, (void*)dy, (void*)dm, dS })
        CK(cudaFree(p));
}

// microseconds an op_gdn takes, both paths, in a graph of 8
void timing(const Step& st, const Case& c, int f) {
    const int T = c.T, gv = st.gv;
    float *dqkv = up(c.qkv), *db = up(c.b), *da = up(c.a), *dA = up(c.A), *ddt = up(c.dtb), *dy = alloc<float>((size_t)T * gv * GD);
    Meta* dm = alloc<Meta>(1);
    CK(cudaMemcpy(dm, c.m.get(), meta_bytes(*c.m), cudaMemcpyHostToDevice));
    void* dS = alloc<uint8_t>(c.S0.size() * (f ? 2 : 4));
    CK(cudaMemset(dS, 0, c.S0.size() * (f ? 2 : 4)));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    float us[2];
    const int keep = gdn_chunk_t;
    for (int chunked = 0; chunked < 2; chunked++) {
        gdn_chunk_t = chunked ? keep : INT_MAX;
        op_gdn(dqkv, db, da, dA, ddt, dS, f, c.stride, dy, gv, T, dm, s);   // (the shared memory attribute outside the capture)
        cudaGraph_t graph;
        cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 8; i++)
            op_gdn(dqkv, db, da, dA, ddt, dS, f, c.stride, dy, gv, T, dm, s);
        CK(cudaStreamEndCapture(s, &graph));
        CK(cudaGraphInstantiate(&ex, graph, nullptr, nullptr, 0));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaGraphLaunch(ex, s));
        float best = 1e9;
        for (int trial = 0; trial < 5; trial++) {
            CK(cudaEventRecord(e0, s));
            for (int i = 0; i < 4; i++)
                CK(cudaGraphLaunch(ex, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms * 1000 / 32);
        }
        us[chunked] = best;
        CK(cudaGraphExecDestroy(ex));
        CK(cudaGraphDestroy(graph));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    gdn_chunk_t = keep;
    printf("%-34s gv %d, state format %d: k_gdn %8.1f us, chunked %7.1f us (%.1fx)\n", st.name, gv, f, us[0], us[1], us[0] / us[1]);
    CK(cudaStreamDestroy(s));
    for (void* p : { (void*)dqkv, (void*)db, (void*)da, (void*)dA, (void*)ddt, (void*)dy, (void*)dm, dS })
        CK(cudaFree(p));
}

int main(int argc, char** argv) {
    const bool times = argc < 2 || strcmp(argv[1], "--no-times");
    // the 35B's 32 v heads, Flash Next's 48; slots 0..2 with more than one buffer (slot 0 with 4), segments that start
    // at another buffer than the first; segments of the token loop (short ones, drafts with checkpoints) beside chunked
    // ones (16 tokens or more), with partial chunks
    const vector<Step> steps = {
        { "T 256, one segment", 32, 1, 0, 0, 2, { { 0, 256, 0, -1 } } },
        { "T 1024, one segment", 32, 1, 0, 0, 2, { { 0, 1024, 0, -1 } } },
        { "T 1024, 4 segments", 32, 4, 0, 0, 2, { { 0, 256, 0, -1 }, { 1, 256, 0, -1 }, { 2, 256, 0, -1 }, { 3, 256, 0, -1 } } },
        { "T 480, mixed", 32, 9, 3, 1, 4,
          { { 0, 301, 2, -1 }, { 1, 5, 1, 0 }, { 3, 3, 0, -1 }, { 2, 40, 1, -1 }, { 4, 16, 0, -1 }, { 5, 15, 0, -1 }, { 6, 1, 0, -1 },
            { 7, 64, 0, -1 }, { 8, 35, 0, -1 } } },
        { "T 200, mixed, gv 48", 48, 4, 2, 1, 3, { { 0, 4, 1, 0 }, { 1, 100, 1, -1 }, { 2, 33, 0, -1 }, { 3, 63, 0, -1 } } },
        { "T 64, short segments", 32, 8, 0, 0, 2,
          { { 0, 8, 0, -1 }, { 1, 8, 0, -1 }, { 2, 8, 0, -1 }, { 3, 8, 0, -1 }, { 4, 8, 0, -1 }, { 5, 8, 0, -1 }, { 6, 8, 0, -1 }, { 7, 8, 0, -1 } } },
    };
    for (const Step& st : steps) {
        Case c;
        make(st, c);
        for (int f = 0; f < 3; f++)
            for (int chunked : { 1, 0 })
                run(st, c, f, chunked);
        fflush(stdout);
    }

    if (times) {
        int dev;
        cudaDeviceProp p;
        CK(cudaGetDevice(&dev));
        CK(cudaGetDeviceProperties(&p, dev));
        printf("times on %s\n", p.name);
        for (int i = 0; i < 3; i++) {
            Case c;
            make(steps[i], c, false);
            for (int f : { 0, 2 })
                timing(steps[i], c, f);
        }
    }
    printf("failures: %d\n", failures);
    return failures != 0;
}
