#pragma once
#include "std.h"
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <new>

// Everything that is code lives in a per-ISA namespace (FB_NS), so TUs compiled with
// different /arch flags never share an inline function. This header holds only types and data.

#ifdef _MSC_VER
#define FB_INLINE __forceinline
#define FB_NOINLINE __declspec(noinline)
#else
#define FB_INLINE inline __attribute__((always_inline))
#define FB_NOINLINE __attribute__((noinline))
#include <cstdlib>
#include <strings.h>
#define _stricmp strcasecmp
#endif

inline void* fb_amalloc(size_t n) {
    return ::operator new(n, std::align_val_t(64));
}
inline void fb_afree(void* p) {
    ::operator delete(p, std::align_val_t(64));
}

#define FB_SCALAR 0
#define FB_SSE42 1
#define FB_AVX2 2
#define FB_AVXVNNI 3
#define FB_AVX512 4
#define FB_AVX512VNNI 5
#define FB_AMX 6

namespace fb {

enum Type : int {
    T_F32,
    T_F16,
    T_BF16,
    T_E4M3,
    T_Q1_0,
    T_Q2_0,
    T_Q4_0,
    T_Q4_1,
    T_Q5_0,
    T_Q5_1,
    T_Q8_0,
    T_Q8_1,
    T_MXFP4,
    T_NVFP4,
    T_Q2_K,
    T_Q3_K,
    T_Q4_K,
    T_Q5_K,
    T_Q6_K,
    T_Q8_K,
    T_TQ1_0,
    T_TQ2_0,
    T_IQ1_S,
    T_IQ1_M,
    T_IQ2_XXS,
    T_IQ2_XS,
    T_IQ2_S,
    T_IQ3_XXS,
    T_IQ3_S,
    T_IQ4_NL,
    T_IQ4_XS,
    T_COUNT
};

struct TypeInfo {
    const char* name;
    int block, bytes;   // elements per block, bytes per block
};
inline constexpr TypeInfo kTypes[T_COUNT] = {
    { "f32", 1, 4 },        { "f16", 1, 2 },      { "bf16", 1, 2 },       { "e4m3", 1, 1 },      { "q1_0", 128, 18 },
    { "q2_0", 64, 18 },     { "q4_0", 32, 18 },   { "q4_1", 32, 20 },     { "q5_0", 32, 22 },    { "q5_1", 32, 24 },
    { "q8_0", 32, 34 },     { "q8_1", 32, 36 },   { "mxfp4", 32, 17 },    { "nvfp4", 64, 36 },   { "q2_K", 256, 84 },
    { "q3_K", 256, 110 },   { "q4_K", 256, 144 }, { "q5_K", 256, 176 },   { "q6_K", 256, 210 },  { "q8_K", 256, 292 },
    { "tq1_0", 256, 54 },   { "tq2_0", 256, 66 }, { "iq1_s", 256, 50 },   { "iq1_m", 256, 56 },  { "iq2_xxs", 256, 66 },
    { "iq2_xs", 256, 74 },  { "iq2_s", 256, 82 }, { "iq3_xxs", 256, 98 }, { "iq3_s", 256, 110 }, { "iq4_nl", 32, 18 },
    { "iq4_xs", 256, 136 },
};

// the kernel tiers, one TU each (isa_*.cpp)
enum Isa : int { ISA_SCALAR, ISA_SSE42, ISA_AVX2, ISA_AVXVNNI, ISA_AVX512, ISA_AVX512VNNI, ISA_AMX, ISA_COUNT };
inline constexpr const char* kIsaNames[ISA_COUNT] = { "scalar", "sse4.2", "avx2", "avx-vnni", "avx512", "avx512-vnni", "amx" };

// CPU features a kernel needs (CpuInfo::feats)
enum : uint32_t {
    F_SSE42 = 1,
    F_AVX2 = 2,
    F_AVXVNNI = 4,
    F_AVX512 = 8,
    F_AVX512VNNI = 16,
    F_AVX512BF16 = 32,
    F_AMX = 64,
};

// C[M x N] = A[M x K] * W[N x K]^T ; this call computes rows [m0, m1) x columns [n0, n1)
// kc, mc: K block / row block of the packed paths, 0 = kernel default
struct GemmArgs {
    int M, N, K;
    const uint8_t* A;   // activations, rows of lda bytes in the kernel's activation format
    size_t lda;
    const uint8_t* W;   // weights, rows of ldw bytes in the kernel's weight format
    size_t ldw;
    uint8_t* C;   // output, rows of ldc bytes in format out
    size_t ldc;
    Type out;
    int nb;               // columns per panel (threads split N into panels)
    int n0, n1, m0, m1;   // this call's columns and rows
    int kc, mc;
};
using GemmFn = void (*)(const GemmArgs&);

// a registered kernel: weights in format w times activations in format a
struct Kernel {
    int isa;   // Isa
    Type w, a;
    uint32_t need;      // CPU features it needs (F_*)
    const char* path;   // compute path: f32, i8, bf16, amx-i8, amx-bf16
    GemmFn fn;
};

// Each ISA TU appends its kernels to out and returns the count. ISA TUs must not instantiate std
// templates: the linker keeps one arbitrary COMDAT copy, which could carry another TU's /arch.
int reg_scalar(Kernel* out);
int reg_sse42(Kernel* out);
int reg_avx2(Kernel* out);
int reg_avxvnni(Kernel* out);
int reg_avx512(Kernel* out);
int reg_avx512vnni(Kernel* out);
int reg_amx(Kernel* out);

// fp16 -> fp32 table for ISAs without F16C; filled at startup
inline float g_f16[65536];

// constexpr lookup tables
template <int N> struct U64Table {
    uint64_t v[N];
};

consteval U64Table<256> make_sign_bytes() {
    U64Table<256> t{};
    for (int i = 0; i < 256; i++)
        for (int b = 0; b < 8; b++)
            if (i >> b & 1)
                t.v[i] |= 0xFFull << (8 * b);
    return t;
}

// 8 sign bits -> 8 bytes of 0x00/0xFF
inline constexpr auto kSignBytes8 = make_sign_bytes();

consteval U64Table<128> make_sign_bytes7() {
    U64Table<128> t{};
    for (int i = 0; i < 128; i++) {
        int p = 0;
        for (int b = 0; b < 7; b++)
            p ^= i >> b & 1;
        int v = i | p << 7;
        for (int b = 0; b < 8; b++)
            if (v >> b & 1)
                t.v[i] |= 0xFFull << (8 * b);
    }

    return t;
}

// 7 sign bits + implied even-parity 8th bit -> 8 bytes of 0x00/0xFF (IQ2/IQ3 sign packing)
inline constexpr auto kSignBytes7 = make_sign_bytes7();

// a * i + b in 8 int16 lanes per i: sub-block scales as pmaddwd operands (gemm.h mk_i8b)
template <int N> struct alignas(16) I16x8Table {
    int16_t v[N][8];
};

template <int N> consteval I16x8Table<N> make_lin16(int a, int b) {
    I16x8Table<N> t{};
    for (int i = 0; i < N; i++)
        for (int l = 0; l < 8; l++)
            t.v[i][l] = (int16_t)(a * i + b);
    return t;
}
inline constexpr auto kOdd16 = make_lin16<16>(2, 1);    // 2 sc + 1 (IQ2_S, IQ3_XXS, IQ3_S)
inline constexpr auto kLs32 = make_lin16<64>(1, -32);   // ls - 32 (IQ4_XS)

// pshufb masks: byte 2c into the 8 int16 lanes of the low half, byte 2c + 1 into the high half's (Q2_K's scales)
struct alignas(32) PairShTable {
    uint8_t v[8][32];
};

consteval PairShTable make_pair_sh() {
    PairShTable t{};
    for (int c = 0; c < 8; c++)
        for (int l = 0; l < 32; l++)
            t.v[c][l] = l % 2 ? 0x80 : 2 * c + l / 16;
    return t;
}
inline constexpr auto kPairSh = make_pair_sh();

inline constexpr int8_t kValuesIQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
// E2M1 magnitudes times two
inline constexpr int8_t kValuesFP4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
// E2M1 magnitudes times two, biased by +12 to unsigned [0..24] for direct vpdpbusd without abs/sign
inline constexpr uint8_t kValuesFP4U8[16] = { 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0 };

// E8M0 shared scale halved (matching e8m0_half in simd.h) for branchless LUT scale loads
struct alignas(64) E8M0Table {
    float v[256];
};

consteval E8M0Table make_e8m0_half() {
    E8M0Table t{};
    float x = 0x1p-128f;
    for (int e = 0; e < 256; e++) {
        t.v[e] = x;
        if (e < 255)
            x *= 2.0f;
    }
    return t;
}
inline constexpr auto kE8M0Half = make_e8m0_half();

}
