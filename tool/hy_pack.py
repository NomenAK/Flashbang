# Hy4.1 Flash (tencent/Hy4.1-flash-INT4: compressed-tensors safetensors, config.json) as GGUFs for a package, arch
# "hy_v4_flash", with llama.cpp's tensor names, shapes and metadata, so they load there too: the text model (--out), its
# Engram table as the text's second shard (--engram, the same file for every quant), the DFly drafter (--dfly: a
# block's tensors under its target layer, "blk.<t>.dfly.", the rest under "dfly.") and the vision encoder (--vision).
# Routed experts (int4, a scale per 128 weights): --quant q4_0 repacks them as they are (each scale four times), q3_K / q2_K
# requantize them through ggml (--ggml: the folder with ggml-base), with --imatrix weighted by llama-imatrix's file, but
# the down matrices of the last 21 layers stay Q4_0: of the ways to spend 6 GB on the Q2, the closest to the Q4.
# Other matrices Q8_0, those stored as FP8 (E4M3 times a scale per 128 x 128 block) from their values; the k and v halves
# of kv_b_proj BF16, as stored; the router, the indexer's head weights and pooling, the hyper-connections, the Engram's
# gates and biases, norms and sinks F32; vision BF16. The Engram's rows of 96 (--engram-quant q4_0 or q8_0) are first rounded
# to E4M3 times their largest weight / 448, as the model was trained to read them, so an engine reads them as they are.
#   python -I tool/hy_pack.py --src <checkpoint folder> --ggml <folder> --quant q2_K --out <text-00001-of-00002.gguf>
#       [--engram <text-00002-of-00002.gguf>] [--dfly <dfly.gguf>] [--vision <mmproj.gguf>] [--imatrix <file.gguf>]
import argparse, ctypes, json, os, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType as T, GGMLQuantizationType as Q, GGML_QUANT_SIZES

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--ggml", required=True)
ap.add_argument("--quant", choices=["q4_0", "q3_K", "q2_K"], default="q2_K")
ap.add_argument("--engram-quant", choices=["q4_0", "q8_0"], default="q8_0")
ap.add_argument("--imatrix")
ap.add_argument("--out")
ap.add_argument("--engram")
ap.add_argument("--dfly")
ap.add_argument("--vision")
ap.add_argument("--threads", type=int, default=os.cpu_count())
a = ap.parse_args()
src = Path(a.src)
C = json.loads((src / "config.json").read_text(encoding="utf-8"))
P, V = C["text_config"], C["vision_config"]
WMAP = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
ARCH = "hy_v4_flash"
SOURCE = "tencent/Hy4.1-flash-INT4@2e1120e7a523a05f1092f066e565e0b55c6e887b"
NL, D, NE = P["num_hidden_layers"], P["hidden_size"], P["n_routed_experts"]
SWA = [t == "sliding_attention" for t in P["layer_types"]]
ENG = [i - 1 for i in P["engram_layer_ids"]]
assert NL == 42 and D == 3072 and NE == 512 and len(ENG) == 4

if os.name == "nt":
    os.add_dll_directory(str(Path(a.ggml).resolve()))
lib = ctypes.CDLL(str(next(Path(a.ggml).resolve() / n for n in ("libggml-base.so", "ggml-base.dll", "libggml-base.dylib")
                           if (Path(a.ggml) / n).exists())))
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_void_p]
pool = ThreadPoolExecutor(a.threads)

heads = {}


def raw(name):   # a checkpoint tensor as stored, memory-mapped
    f = WMAP[name]
    if f not in heads:
        with open(src / f, "rb") as fp:
            n = struct.unpack("<Q", fp.read(8))[0]
            heads[f] = (n, json.loads(fp.read(n)))
    n, h = heads[f]
    t = h[name]
    dt = {"BF16": np.uint16, "F32": np.float32, "F8_E4M3": np.uint8, "I32": np.uint32}[t["dtype"]]
    return np.memmap(src / f, dtype=dt, mode="r", offset=8 + n + t["data_offsets"][0], shape=tuple(t["shape"])), t["dtype"]


def bf(x):   # bf16 bits -> f32
    return (np.asarray(x, dtype=np.uint32) << 16).view(np.float32)


b8 = np.arange(256)
E4M3 = (np.where(b8 & 0x78, (8 + (b8 & 7)) * 2.0 ** ((b8 >> 3 & 15) - 10), (b8 & 7) * 2.0 ** -9) * np.where(b8 & 128, -1, 1)).astype(np.float32)


def fp8_rows(x):   # each row rounded to the nearest E4M3 (ties to even) times its largest magnitude / 448
    s = np.maximum(np.abs(x).max(-1, keepdims=True), 1e-12) / 448
    x = x / s
    q = np.ldexp(np.float32(1), np.maximum(np.frexp(np.abs(x))[1] - 4, -9)).astype(np.float32)   # 3 mantissa bits; subnormals 2^-9
    return (np.round(x / q) * q * s).astype(np.float32)


def nibbles(p):   # [..][k / 8] words, the first weight lowest -> codes [..][k] (weight + 8)
    b = np.ascontiguousarray(p).view(np.uint8)
    c = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), np.uint8)
    c[..., 0::2] = b & 15
    c[..., 1::2] = b >> 4
    return c


def f32(name):   # a tensor's values, whatever it is stored as
    base = name.removesuffix(".weight")
    if name not in WMAP:
        s = bf(raw(base + ".weight_scale")[0])
        return (nibbles(raw(base + ".weight_packed")[0]).astype(np.float32) - 8) * np.repeat(s, 128, axis=-1)
    x, dt = raw(name)
    if dt == "BF16":
        return bf(x)
    if dt == "F8_E4M3":
        s = bf(raw(base + ".weight_scale")[0])
        return E4M3[np.asarray(x)] * np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)
    return np.asarray(x, dtype=np.float32)


def bf16(name):   # its bits, rounded when it is not stored as bf16
    if name in WMAP and raw(name)[1] == "BF16":
        return raw(name)[0]
    u = np.ascontiguousarray(f32(name)).view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)


def shape(name):
    if name in WMAP:
        return raw(name)[0].shape
    r, k = raw(name.removesuffix(".weight") + ".weight_packed")[0].shape
    return r, k * 8


def quant(x, qt, split=True, im=None):   # f32 [rows][k] -> ggml blocks, rows split over the threads
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, x.shape[-1])
    bs, ts = GGML_QUANT_SIZES[qt]
    rows, k = x.shape
    out = np.empty((rows, k // bs * ts), np.uint8)
    step = max(1, -(-rows // (a.threads * 4))) if split else rows

    def run(r):
        lib.ggml_quantize_chunk(int(qt), x[r:].ctypes.data, out[r:].ctypes.data, 0, min(step, rows - r), k,
                                None if im is None else im.ctypes.data)
    if split:
        list(pool.map(run, range(0, rows, step)))
    else:
        run(0)
    return out


def q4_blocks(p, s):   # int4 as Q4_0: an f16 scale, then code j | code j + 16 << 4
    c = nibbles(p).reshape(p.shape[0], -1, 32)
    b = np.empty(c.shape[:-1] + (18,), np.uint8)
    b[..., :2] = np.repeat(bf(s).astype(np.float16), 4, axis=-1)[..., None].view(np.uint8)
    b[..., 2:] = c[..., :16] | (c[..., 16:] << 4)
    return b.reshape(p.shape[0], -1)


U64 = ("layer_multipliers", "head_offsets", "head_vocab_sizes")   # as llama.cpp reads them


class Out:   # a GGUF written as a stream: every tensor's info first, then the data in the same order
    def __init__(self, path, arch, kv):
        self.path, self.arch, self.kv, self.ts = path, arch, kv, []

    def add(self, name, shape, qt, make):   # shape: rows first; make() -> the tensor's bytes, or an iterator over them
        self.ts.append((name, tuple(shape), qt, make))

    def write(self):
        w = GGUFWriter(self.path, self.arch)
        for k, v in self.kv.items():
            if k.startswith("split."):
                w.add_key_value(k, v, T.INT32 if k == "split.tensors.count" else T.UINT16)
            elif k.endswith(U64):
                w.add_key_value(k, v, T.ARRAY, T.UINT64)
            else:
                (w.add_bool if isinstance(v, bool) else w.add_uint32 if isinstance(v, int) else w.add_float32 if isinstance(v, float) else
                 w.add_string if isinstance(v, str) else w.add_array)(k, v)
        for name, shape, qt, _ in self.ts:
            bs, tsz = GGML_QUANT_SIZES[qt]
            nb = int(np.prod(shape, dtype=np.int64)) // bs * tsz
            if qt == Q.F32:
                w.add_tensor_info(name, shape, np.dtype(np.float32), nb, raw_dtype=qt)
            else:
                w.add_tensor_info(name, shape[:-1] + (shape[-1] // bs * tsz,), np.dtype(np.uint8), nb, raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        f = w.fout[0]
        w.write_padding(f, f.tell())
        for i, (name, shape, qt, make) in enumerate(self.ts):
            bs, tsz = GGML_QUANT_SIZES[qt]
            want, n = int(np.prod(shape, dtype=np.int64)) // bs * tsz, 0
            t = make()
            for part in [t] if isinstance(t, np.ndarray) else t:
                f.write(memoryview(np.ascontiguousarray(part)).cast("B"))
                n += part.nbytes
            assert n == want, (name, n, want, shape, qt)
            w.write_padding(f, n)
            print(f"[{i + 1}/{len(self.ts)}] {name} {qt.name} {shape}", flush=True)
        w.close()


def mat(o, name, ck, qt=Q.Q8_0):
    o.add(name, shape(ck), qt, (lambda: f32(ck)) if qt == Q.F32 else (lambda: bf16(ck)) if qt == Q.BF16 else
          (lambda: quant(f32(ck), qt)))


def vec(o, name, ck):
    mat(o, name, ck, Q.F32)


def stack(o, name, cks, f=np.stack):
    o.add(name, f([np.empty(shape(c), np.float32) for c in cks]).shape, Q.F32, lambda: f([f32(c) for c in cks]))


IM = {}
if a.imatrix:
    IM = {t.name: np.array(t.data, dtype=np.float32).reshape(tuple(int(n) for n in t.shape[::-1])) for t in GGUFReader(a.imatrix).tensors}


def importance(name):   # mean squared inputs [expert][k], None without a file; of an expert it never saw: ones
    if not IM:
        return None
    s, n = IM[name + ".in_sum2"], IM[name + ".counts"].reshape(-1, 1)
    return np.ascontiguousarray(np.where(n > 0, s.reshape(NE, -1) / np.maximum(n, 1), 1).astype(np.float32))


def experts(o, name, ck, r0, rows, qt):   # rows r0 .. of each expert's int4 matrix, as [512][rows][k]
    p, s = raw(ck + "_packed")[0], raw(ck + "_scale")[0]
    k = p.shape[-1] * 8

    def make():
        im = importance(name) if qt != Q.Q4_0 else None

        def one(e):   # one thread an expert
            pe, se = np.asarray(p[e, r0:r0 + rows]), np.asarray(s[e, r0:r0 + rows])
            if qt == Q.Q4_0:
                return q4_blocks(pe, se)
            x = (nibbles(pe).astype(np.float32) - 8) * np.repeat(bf(se), 128, axis=-1)
            return quant(x, qt, False, None if im is None else im[e])
        return np.stack(list(pool.map(one, range(NE))))
    o.add(name, (NE, rows, k), qt, make)


def kv_halves(o, b, ck, nh):   # kv_b_proj, per head 192 rows of k then 256 of v, as k_b [head][512][192] and v_b [head][256][512]
    nk, nv, r = P["qk_nope_head_dim"], P["v_head_dim"], P["kv_lora_rank"]
    assert raw(ck)[1] == "BF16"
    x = lambda: np.asarray(raw(ck)[0]).reshape(nh, nk + nv, r)
    o.add(f"{b}.attn_k_b.weight", (nh, r, nk), Q.BF16, lambda: x()[:, :nk].transpose(0, 2, 1))
    o.add(f"{b}.attn_v_b.weight", (nh, nv, r), Q.BF16, lambda: x()[:, nk:])


def attention(o, b, pre, nh):
    vec(o, f"{b}.attn_sinks.weight", f"{pre}.learnable_sink_param")
    mat(o, f"{b}.attn_q_a.weight", f"{pre}.q_a_proj.weight")
    vec(o, f"{b}.attn_q_a_norm.weight", f"{pre}.q_a_layernorm.weight")
    mat(o, f"{b}.attn_q_b.weight", f"{pre}.q_b_proj.weight")
    mat(o, f"{b}.attn_kv_a_mqa.weight", f"{pre}.kv_a_proj_with_mqa.weight")
    vec(o, f"{b}.attn_kv_a_norm.weight", f"{pre}.kv_a_layernorm.weight")
    kv_halves(o, b, f"{pre}.kv_b_proj.weight", nh)
    mat(o, f"{b}.attn_gate.weight", f"{pre}.linear_gate.weight")
    mat(o, f"{b}.attn_output.weight", f"{pre}.o_proj.weight")
    vec(o, f"{b}.post_attention_norm.weight", f"{pre}.post_proj_norm.weight")


def engram_kv():
    maps = [np.asarray(raw(f"model.layers.{l}.engram_layer.lookup_table")[0]).view(np.int32) for l in ENG]
    n = int(maps[0].max()) + 1   # the compressed vocabulary: a dense range from 0, the same in every layer
    assert all(np.array_equal(m, maps[0]) for m in maps) and maps[0].min() == 0 and len(np.unique(maps[0])) == n
    ng, nh = P["engram_max_ngram_size"], P["engram_n_head_per_ngram"]
    primes = [p for l in ENG for g in P["engram_layer_head_vocab_sizes"][str(l + 1)] for p in g]
    mult = []
    for l in ENG:
        r = np.random.default_rng(P["engram_seed"] + 10007 * (l + 1))
        mult += [int(m) for m in r.integers(0, max(1, (np.iinfo(np.int64).max // n) // 2), size=ng) * 2 + 1]
    return {
        f"{ARCH}.ple.layers": ENG, f"{ARCH}.ple.ngram_size": ng, f"{ARCH}.ple.heads_per_ngram": nh,
        f"{ARCH}.embedding_length_per_layer_input": P["engram_n_embed_per_ngram"] // nh,
        f"{ARCH}.ple.layer_multipliers": mult,
        f"{ARCH}.ple.head_offsets": [int(x) for x in np.cumsum([0] + primes[:-1], dtype=np.int64)],
        f"{ARCH}.ple.head_vocab_sizes": primes,
        f"{ARCH}.engram.pad_token_id": P["engram_pad_id"],
        f"{ARCH}.engram.token_map": [int(x) for x in maps[0]] + list(range(len(maps[0]), P["vocab_size"])),
    }


def tokenizer_kv():
    t = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    added = {x["id"]: x for x in t["added_tokens"]}
    names = {i: s for s, i in t["model"]["vocab"].items()} | {i: x["content"] for i, x in added.items()}
    n = P["vocab_size"]
    looks = lambda s: s.startswith(("<|", "<｜")) and s.endswith(("|>", "｜>"))   # special by its spelling, as llama.cpp has it
    kind = lambda i: 5 if i not in names else 1 if i not in added else 3 if added[i]["special"] or looks(names[i]) else 4   # unused, normal, control, user
    return {
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "hy_v4",
        "tokenizer.ggml.tokens": [names.get(i, f"[PAD{i}]") for i in range(n)],
        "tokenizer.ggml.token_type": [kind(i) for i in range(n)],
        "tokenizer.ggml.merges": [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]],
        "tokenizer.ggml.bos_token_id": P["bos_token_id"], "tokenizer.ggml.eos_token_id": P["eos_token_id"],
        "tokenizer.ggml.padding_token_id": P["pad_token_id"],
        "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_eos_token": False, "tokenizer.ggml.clean_spaces": False,
        "tokenizer.chat_template": (src / "chat_template.jinja").read_text(encoding="utf-8"),
    }


def text_kv():
    r = P["rope_parameters"]
    k = {
        "block_count": NL, "context_length": P["max_position_embeddings"], "embedding_length": D,
        "feed_forward_length": P["intermediate_size"], "vocab_size": P["vocab_size"],
        "attention.head_count": [P["swa_num_attention_heads"] if s else P["num_attention_heads"] for s in SWA],
        "attention.head_count_kv": 1, "attention.layer_norm_rms_epsilon": float(P["rms_norm_eps"]),
        "attention.q_lora_rank": P["q_lora_rank"], "attention.kv_lora_rank": P["kv_lora_rank"],
        "attention.key_length": P["kv_lora_rank"] + P["qk_rope_head_dim"], "attention.value_length": P["kv_lora_rank"],
        "attention.key_length_mla": P["qk_head_dim"], "attention.value_length_mla": P["v_head_dim"],
        "attention.sliding_window": P["sliding_window"], "attention.sliding_window_pattern": SWA,
        "attention.indexer.head_count": P["index_n_heads"], "attention.indexer.key_length": P["index_head_dim"],
        "attention.indexer.top_k": P["index_topk"], "attention.indexer.types": [not s for s in SWA],
        "attention.indexer.kpool": P["compressed_indexer_compress_ratio"], "attention.indexer.kpool_select_tail": True,
        "rope.dimension_count": P["qk_rope_head_dim"],
        "rope.freq_base": float(r["deepseek_sparse_attention"]["rope_theta"]),
        "rope.freq_base_swa": float(r["sliding_attention"]["rope_theta"]),
        "rope.dimension_sections": r["sliding_attention"]["mrope_section"] + [0],
        "leading_dense_block_count": P["first_k_dense_replace"], "expert_count": NE,
        "expert_used_count": P["num_experts_per_tok"], "expert_feed_forward_length": P["moe_intermediate_size"],
        "expert_latent_length": P["routed_expert_hidden_size"], "expert_shared_count": P["n_shared_experts"],
        "expert_weights_scale": float(P["routed_scaling_factor"]), "expert_weights_norm": True, "expert_gating_func": 2,
        "swiglu_clamp_exp": [float(P["swiglu_limit"])] * NL,
        "hyper_connection.count": P["hc_mult"], "hyper_connection.epsilon": float(P["hc_eps"]),
        "hyper_connection.magnitude": float(P["hc_magnitude"]),
    }
    return {"general.type": "model", "general.name": "Hy4.1 Flash", "general.source": SOURCE, "general.quantization_version": 2,
            **({"quantize.imatrix.file": Path(a.imatrix).name} if a.imatrix and a.quant != "q4_0" else {}),
            **{f"{ARCH}.{n}": v for n, v in k.items()}, **engram_kv(), **tokenizer_kv()}


def text(path, qt):
    o = Out(path, ARCH, text_kv() if path else {})
    mat(o, "token_embd.weight", "model.embed_tokens.weight")
    vec(o, "output_norm.weight", "model.norm.weight")
    mat(o, "output.weight", "lm_head.weight")
    for t in ("fn", "base", "scale"):
        vec(o, f"output_hc_{t}.weight", f"model.hc_head.hc_head_{t}")
    for l in range(NL):
        b, pre = f"blk.{l}", f"model.layers.{l}"
        for t, c in (("attn", "attn"), ("ffn", "mlp")):
            for k in ("fn", "base", "scale"):
                vec(o, f"{b}.hc_{t}_{k}.weight", f"{pre}.hc_{c}_layer.hc_pre.hc_{k}")
        vec(o, f"{b}.attn_norm.weight", f"{pre}.input_layernorm.weight")
        vec(o, f"{b}.ffn_norm.weight", f"{pre}.post_attention_layernorm.weight")
        attention(o, b, f"{pre}.self_attn", P["swa_num_attention_heads"] if SWA[l] else P["num_attention_heads"])
        if not SWA[l]:
            ix = f"{pre}.self_attn.compressed_indexer"
            mat(o, f"{b}.indexer.attn_k.weight", f"{ix}.token_key_projection.weight")
            mat(o, f"{b}.indexer.attn_q_b.weight", f"{ix}.query_projection.weight")
            for t, c in (("indexer.k_norm.weight", "token_key_norm.weight"), ("indexer.proj.weight", "head_weight_projection.weight"),
                         ("indexer_compressor_value.weight", "key_value_projection.weight"),
                         ("indexer_compressor_gate.weight", "key_gate_projection.weight"),
                         ("indexer_compressor_ape.weight", "intra_group_ape"), ("indexer_compressor_norm.weight", "key_norm.weight")):
                vec(o, f"{b}.{t}", f"{ix}.{c}")
        if l in ENG:
            e, hc = f"{pre}.engram_layer", range(P["hc_mult"])
            kv = [f"{e}.key_projs.{c}" for c in hc] + [f"{e}.value_proj"]
            o.add(f"{b}.engram_kv.weight", (len(kv) * D, shape(kv[0] + ".weight")[1]), Q.Q8_0,
                  lambda kv=kv: quant(np.concatenate([f32(k + ".weight") for k in kv]), Q.Q8_0))
            stack(o, f"{b}.engram_kv_b.weight", [k + ".bias" for k in kv])
            stack(o, f"{b}.engram_gate.weight", [f"{e}.norm_{t}.{c}.weight" for t in ("key", "query") for c in hc],
                  lambda x: np.stack([x[c] * x[c + len(x) // 2] for c in range(len(x) // 2)]))
            stack(o, f"{b}.engram_lookup_norm.weight", [f"{e}.lookup_per_head_norms.{c}.weight" for c in range(16)])
            stack(o, f"{b}.engram_hc_scale.weight", [f"{e}.unified_per_hc_scales.{c}" for c in hc])
            vec(o, f"{b}.engram_pre_gamma.weight", f"{e}.unified_pre_gamma")
        m = f"{pre}.mlp"
        if l < P["first_k_dense_replace"]:
            for t in ("gate", "up", "down"):
                mat(o, f"{b}.ffn_{t}.weight", f"{m}.{t}_proj.weight")
            vec(o, f"{b}.post_ffw_norm.weight", next(k for k in WMAP if k.startswith(f"{m}.post_") and k.endswith("_norm.weight")))
            continue
        mat(o, f"{b}.ffn_gate_inp.weight", f"{m}.gate.weight", Q.F32)
        vec(o, f"{b}.exp_probs_b.bias", f"{m}.gate.e_score_correction_bias")
        mat(o, f"{b}.ffn_routed_down.weight", f"{m}.routed_expert_down_proj.weight")
        mat(o, f"{b}.ffn_routed_up.weight", f"{m}.routed_expert_up_proj.weight")
        for t in ("gate", "up", "down"):
            mat(o, f"{b}.ffn_{t}_shexp.weight", f"{m}.shared_experts.{t}_proj.weight")
        vec(o, f"{b}.post_ffw_norm.weight", f"{m}.combine_output_norm.weight")
        ff = P["moe_intermediate_size"]
        experts(o, f"{b}.ffn_gate_exps.weight", f"{m}.experts.gate_up_proj", 0, ff, qt)
        experts(o, f"{b}.ffn_up_exps.weight", f"{m}.experts.gate_up_proj", ff, ff, qt)
        experts(o, f"{b}.ffn_down_exps.weight", f"{m}.experts.down_proj", 0, P["routed_expert_hidden_size"], Q.Q4_0 if l >= NL // 2 else qt)
    o.kv |= {"split.no": 0, "split.count": 2, "split.tensors.count": len(o.ts) + 1}
    return o


def engram(path, qt, ntensors):   # the four layers' tables, one after another
    ts = [raw(f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight")[0] for l in ENG]
    o = Out(path, ARCH, {"split.no": 1, "split.count": 2, "split.tensors.count": ntensors})
    step = 1 << 16

    def make():
        for t in ts:
            for r in range(0, len(t), step * 64):   # 64 pieces side by side
                yield from pool.map(lambda i: quant(fp8_rows(bf(t[i:i + step])), qt, False), range(r, min(r + step * 64, len(t)), step))
    o.add("per_layer_token_embd.weight", (sum(len(t) for t in ts), ts[0].shape[1]), qt, make)
    o.write()


def dfly(path):   # DFly2.1: five layers over the target's KV and picks, their own head, the logit correction, the confidence head
    k = {n.removeprefix("dfly_"): v for n, v in C.items() if n.startswith("dfly_") and isinstance(v, (bool, int, float, str, list))}
    o = Out(path, "hy_v4_dfly", {"general.source": SOURCE, **{f"dfly.{n}": v for n, v in k.items()}})
    m = "model.dfly_layers"
    for l in range(C["dfly_num_hidden_layers"]):
        b, pre = f"blk.{C['dfly_target_kv_layers'][l]}.dfly", f"{m}.{l}"   # beside the target layer whose KV it reads
        vec(o, f"{b}.attn_norm.weight", f"{pre}.input_layernorm.weight")
        attention(o, b, f"{pre}.self_attn", P["num_attention_heads"])
        vec(o, f"{b}.ffn_norm.weight", f"{pre}.post_attention_layernorm.weight")
        for t in ("gate", "up", "down"):
            mat(o, f"{b}.ffn_{t}.weight", f"{pre}.mlp.{t}_proj.weight")
    mat(o, "dfly.fuse.eh_proj.weight", f"{m}.mtp_fusion.eh_proj.weight")
    for t in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2"):
        vec(o, f"dfly.fuse.{t}", f"{m}.mtp_fusion.{t}")
    vec(o, "dfly.output_norm.weight", f"{m}.final_norm.weight")
    mat(o, "dfly.output.weight", f"{m}.lm_head.weight")
    for t in ("gate", "up", "down", "out"):
        mat(o, f"dfly.lc.{t}.weight", f"{m}.logit_correction.{t}_proj.weight", Q.BF16 if t == "out" else Q.Q8_0)   # out: rows of 128
    for t in ("hidden_norm.weight", "embed_norm.weight", "slot_scale"):
        vec(o, f"dfly.lc.{t}", f"{m}.logit_correction.{t}")
    vec(o, "dfly.conf.weight", f"{m}.confidence_head.proj.weight")
    vec(o, "dfly.conf.bias", f"{m}.confidence_head.proj.bias")
    o.write()


def vision(path):
    ip = json.loads((src / "processor_config.json").read_text())["image_processor"]
    o = Out(path, "clip", {
        "general.type": "mmproj", "general.source": SOURCE, "clip.has_vision_encoder": True, "clip.projector_type": ARCH, "clip.use_gelu": True,
        "clip.vision.projection_dim": V["out_hidden_size"], "clip.vision.image_size": V["max_image_size"],
        "clip.vision.patch_size": V["patch_size"], "clip.vision.embedding_length": V["hidden_size"],
        "clip.vision.feed_forward_length": V["intermediate_size"], "clip.vision.block_count": V["num_hidden_layers"],
        "clip.vision.attention.head_count": V["num_attention_heads"], "clip.vision.attention.layer_norm_epsilon": float(V["rms_norm_eps"]),
        "clip.vision.spatial_merge_size": V["spatial_merge_size"], "clip.vision.image_mean": ip["image_mean"],
        "clip.vision.image_std": ip["image_std"], "clip.vision.image_min_pixels": ip["min_pixels"],
        "clip.vision.image_max_pixels": ip["max_pixels"]})
    vec(o, "v.patch_embd.weight", "vit.embeddings.patch_embedding.weight")
    vec(o, "v.patch_embd.bias", "vit.embeddings.patch_embedding.bias")
    pe = "vit.embeddings.position_embedding.weight"   # row 0: an unused class token's
    o.add("v.position_embd.weight", (shape(pe)[0] - 1, shape(pe)[1]), Q.F32, lambda: f32(pe)[1:])
    fc = {shape(k)[0]: k.split(".")[4] for k in WMAP if k.startswith("vit.layers.0.mlp.") and k.endswith(".weight")}   # by output width
    for l in range(V["num_hidden_layers"]):
        b, pre = f"v.blk.{l}", f"vit.layers.{l}"
        for t, c in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"), ("attn_out", "self_attn.o_proj"),
                     ("ffn_up", "mlp." + fc[V["intermediate_size"]]), ("ffn_down", "mlp." + fc[V["hidden_size"]])):
            mat(o, f"{b}.{t}.weight", f"{pre}.{c}.weight", Q.BF16)
            vec(o, f"{b}.{t}.bias", f"{pre}.{c}.bias")
        for t, c in (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm")):
            vec(o, f"{b}.{t}.weight", f"{pre}.{c}.weight")
            vec(o, f"{b}.{t}.bias", f"{pre}.{c}.bias")
    vec(o, "mm.pre_norm.weight", "vit.perceive.norm.weight")
    vec(o, "v.image_newline", "vit.perceive.image_newline")
    for i in (0, 2):
        vec(o, f"mm.{i}.weight", f"vit.perceive.proj.{i}.weight")
        vec(o, f"mm.{i}.bias", f"vit.perceive.proj.{i}.bias")
    o.write()


QT = {"q4_0": Q.Q4_0, "q8_0": Q.Q8_0, "q3_K": Q.Q3_K, "q2_K": Q.Q2_K}
lib.ggml_quantize_init(int(QT[a.quant]))
if a.dfly:
    dfly(a.dfly)
if a.vision:
    vision(a.vision)
if a.out or a.engram:
    t = text(a.out, QT[a.quant])
    if a.out:
        t.write()
    if a.engram:
        engram(a.engram, QT[a.engram_quant], len(t.ts) + 1)
