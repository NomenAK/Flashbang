#pragma once
// Hy4.1 Flash (HY, llama.cpp's hy_v4_flash): 155B MoE, 12B active a token, with 64B of Engram n-gram tables and a 1M
// context. Its shape is compile time: rt/hy.h sizes its buffers and kernels from it.
#include "info.h"

namespace hy {

constexpr int D = 3072;               // width of one residual stream
constexpr int NB = 4;                 // residual streams (identity hyper-connections)
constexpr int DR = D * NB;            // the residual, floats per token
constexpr int NL = 42;                // layers
constexpr int NDENSE = 1;             // the first layer's FFN is dense, the others' routed
constexpr int NE = 512;               // routed experts
constexpr int TOPK = 16;              // experts per token
constexpr int FF = 1536;              // FFN width of an expert (and of the shared expert)
constexpr int DL = 1536;              // the routed experts' latent width
constexpr int DFF = 13824;            // FFN width of the dense layer
constexpr int AHS = 32, AHW = 64;     // attention heads of a sparse and of a window layer, over one shared latent
constexpr int AD = 512, RD = 64;      // latent size (K = V), rotary dims (a key beside the latent)
constexpr int AK = AD + RD;           // a stored row: latent | rotated key
constexpr int QN = 192, QH = QN + RD; // a head's q before absorption: plain | rotary dims
constexpr int VH = 256;               // a head's value size
constexpr int QR = 1024;              // q low rank
constexpr int WIN = 512;              // sliding window (the token itself and the 511 before it)
constexpr int IH = 16, ID = 128;      // indexer heads, head size (its last RD dims rotary)
constexpr int POOL = 4;               // positions a pooled index key
constexpr int ITOP = 511;             // earlier pools a query keeps, beside its own
constexpr int NV = 120832;            // vocabulary
constexpr int NG = 4;                 // Engram layers
constexpr int NGH = 16;               // Engram rows a token and layer: 2- and 3-grams, 8 heads each
constexpr int ED = 96;                // Engram row width
constexpr int NDF = 5, DS = 7;         // the DFly drafter: blocks, drafts a pass
constexpr int DFT = 25;               // its block b reads the KV and picks of layer DFT + 4 b
constexpr int DFDF = 9216, DLR = 128; // its FFN width, its logit correction's rank
constexpr int DMASK = 120009;         // the token of its rows after the first
constexpr int MIX = 2 * NB;           // hyper-connection coefficients a sublayer: pre, post
constexpr bool is_attn(int l) { return l == 0 || l % 4 == 1; }   // sparse layers; the others attend to a window
constexpr int attn_before(int l) { return l ? attn_before(l - 1) + is_attn(l - 1) : 0; }   // sparse layers below l
constexpr int NATT = attn_before(NL), NWIN = NL - NATT;
static_assert(NATT == 12 && is_attn(41));

}   // namespace hy

inline constexpr ModelInfo hy41_flash = {
    .id = "hy",
    .name = "Hy4.1 Flash",
    .stem = "Hy4.1-Flash",
    .arch = Arch::HY,
    .shape = { hy::D, hy::NL, hy::FF, 0, hy::AHS, 1, hy::NV },
    .image_pad = 120120,
    .defaults = "expert_policy hybrid; prefill_balance 1",
};
