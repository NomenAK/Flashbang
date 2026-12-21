#define main fbop_main
#include "../src/fbop_bench.cpp"
#undef main
#include "../rt/cpugemm.h"
#include "../rt/glue.h"

int main(int argc, char** argv) {
    bool m5n_shapes = false;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--m5n"))
            m5n_shapes = true;
    for (int i = 0; i < 65536; i++)
        g_f16[i] = f16_soft((uint16_t)i);
    auto seconds_now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    cpug::g_reg.init();
    const Glue glue = fb::detect_cpu().feats & fb::F_AVX2 ? glue_avx2() : glue_base();
    if (m5n_shapes) {
        cpug::g_reg.rows = true;
        puts("shape,format,rows,isa,us,scalar_error");
        struct Shape { const char* name; int K, N; };
        for (Shape sh : { Shape{ "up_768x4096", 768, 4096 }, Shape{ "down_4096x768", 4096, 768 } }) {
            for (Type wt : { T_MXFP4, T_Q2_K, T_Q3_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S }) {
                const Type at = (Type)cpug::act_type(wt, sh.K);
                for (int M : { 1, 2, 4, 8, 16, 64 }) {
                    Problem p(M, sh.N, sh.K);
                    const auto& W = p.weights(wt);
                    p.acts(at);
                    vector<float> actual((size_t)M * sh.N);
                    vector<uint8_t> scratch;
                    auto call = [&] {
                        cpug::gemm(wt, W.data(), row_bytes(wt, sh.K), p.af.data(), M, sh.K, actual.data(), sh.N, scratch, glue.quant);
                    };
                    call();
                    const double t0 = seconds_now();
                    int calls = 0;
                    do {
                        call();
                        calls++;
                    } while (seconds_now() - t0 < .15);
                    const double us = (seconds_now() - t0) / calls * 1e6;
                    const auto* selected = cpug::g_reg.pick(wt, at, M, sh.K);
                    const double scalar_error = verify(*selected, p, T_F32, nullptr, 0, 0);
                    printf("%s,%s,%d,%s,%.2f,%.8g\n", sh.name, kTypes[wt].name, M, kIsaNames[selected->isa], us, scalar_error);
                    if (scalar_error > 1e-3)
                        return 1;
                }
            }
        }
        return 0;
    }

    puts("format,rows,highest,selected,highest_us,rows_us,relative_error,scalar_error,highest_hash,rows_hash");
    for (Type wt : { T_Q2_K, T_Q3_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_IQ4_XS, T_IQ4_NL, T_Q2_0, T_MXFP4 }) {
        const bool down = wt == T_IQ4_NL || wt == T_Q2_0 || wt == T_MXFP4;
        const int K = down ? 640 : 2560, N = down ? 2560 : 640;
        const Type at = down ? T_Q8_0 : T_Q8_K;
        for (int M : { 1, 2, 3, 4, 5, 8, 16, 32, 64 }) {
            Problem p(M, N, K);
            const auto& W = p.weights(wt);
            p.acts(at);
            vector<float> actual((size_t)M * N), reference(actual.size());
            vector<uint8_t> scratch;
            double seconds[2] = {};
            for (int rep = 0; rep < 2; rep++) {
                for (int trial = 0; trial < 2; trial++) {
                    const int policy = trial ^ rep;
                    cpug::g_reg.rows = policy;
                    auto call = [&] {
                        cpug::gemm(wt, W.data(), row_bytes(wt, K), p.af.data(), M, K, actual.data(), N, scratch, glue.quant);
                    };

                    call();
                    if (!policy)
                        reference = actual;
                    const double t0 = seconds_now();
                    int calls = 0;
                    do {
                        call();
                        calls++;
                    } while (seconds_now() - t0 < .15);
                    seconds[policy] += (seconds_now() - t0) / calls / 2;
                }
            }

            cpug::g_reg.rows = true;
            const auto* selected = cpug::g_reg.pick(wt, at, M, K);
            cpug::gemm(wt, W.data(), row_bytes(wt, K), p.af.data(), M, K, actual.data(), N, scratch, glue.quant);
            double error = 0, scale = 0;
            for (size_t i = 0; i < actual.size(); i++) {
                error = std::max(error, (double)fabs(actual[i] - reference[i]));
                scale = std::max(scale, (double)fabs(reference[i]));
            }

            const double relative = error / std::max(scale, 1e-30);
            const double scalar_error = verify(*selected, p, T_F32, nullptr, 0, 0);
            auto hash = [](const vector<float>& values) {
                uint64_t h = 1469598103934665603ull;
                for (float v : values) {
                    uint32_t bits;
                    memcpy(&bits, &v, 4);
                    h = (h ^ bits) * 1099511628211ull;
                }

                return h;
            };

            printf("%s,%d,%s,%s,%.2f,%.2f,%.8g,%.8g,%016llx,%016llx\n", kTypes[wt].name, M, kIsaNames[cpug::g_reg.best[wt][at]->isa],
                   kIsaNames[selected->isa], seconds[0] * 1e6, seconds[1] * 1e6, relative, scalar_error,
                   (unsigned long long)hash(reference), (unsigned long long)hash(actual));
            if (relative > 1e-3 || scalar_error > 1e-3)
                return 1;
        }
    }

    return 0;
}
