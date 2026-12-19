#pragma once
// Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B; llama.cpp's muse-glimmer): a dense transformer, 3 of 4 layers
// sliding-window attention and every 4th global, run by rt/dense.h's Muse Glimmer variant (dn::mg)
#include "info.h"

inline constexpr ModelInfo muse_glimmer15 = {
    .id = "glimmer",
    .name = "Muse Glimmer 1.5",
    .stem = "Muse-Glimmer-1.5-30B",
    .arch = Arch::DENSE,
    .shape = {
        .width = 6656,
        .layers = 52,
        .ffn = 19968,
        .gdn_v_heads = 0,
        .attn_heads = 32,
        .attn_kv_heads = 2,
        .vocab = 202048,
    },
    .image_pad = 200092,
};
