# A PyTorch reference of Hy4.1 Flash's vision encoder (rt/hy_vision.h; transformers' modeling_hy_v4_vl.py,
# HYV4VLVisionModel) over its vision GGUF, in f32 on one GPU. It reads an image as --mode vision does (int32 width, int32
# height, then height x width x 3 RGB bytes, sides multiples of 32, already resized) and writes the rows the engine emits
# as f32 to <image>.ref.f32: (wt + 1) x ht of 3072, each row of merged tokens followed by v.image_newline; then compares
# the engine's <image>.f32 with it, if there is one. --tanh takes the tanh form of the MLP's GELU, as llama.cpp does
# (issue 33573): its rows go to <image>.ref-tanh.f32 and are compared with <image>.ref.f32.
#   python -I tool/hy_vis_ref.py <vision.gguf> <image> [--stats] [--tanh]     the reference (--stats: activations' largest values)
#   python -I tool/hy_vis_ref.py --cmp <image>                                <image>.f32 against <image>.ref.f32
#   python -I tool/hy_vis_ref.py --make <picture> <image> --size WxH          an input: the picture resized (bicubic)
import argparse, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--cmp", action="store_true")
ap.add_argument("--make", action="store_true")
ap.add_argument("--size")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--tanh", action="store_true")
ap.add_argument("--dev", default="cuda")
a = ap.parse_args()


def compare(img, got=".f32"):
    if not Path(img + got).exists():
        print(f"no {img + got}: run rt\\flashbang.exe --mode vision --image {img}")
        return
    w, h = np.fromfile(img, np.int32, 2)
    wt, ht = w // 32, h // 32
    g, r = (np.fromfile(img + s, np.float32).reshape((wt + 1) * ht, -1).astype(np.float64) for s in (got, ".ref.f32"))
    m = np.arange(len(r)) % (wt + 1) < wt
    cos = (g * r).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1))
    print(f"{img}{got}: {m.sum()} image rows, relative L2 {np.linalg.norm((g - r)[m]) / np.linalg.norm(r[m]):.3e}, "
          f"cosine min {cos[m].min():.6f} mean {cos[m].mean():.6f}; newline rows max |diff| {np.abs((g - r)[~m]).max():.3g}")


if a.make:
    from PIL import Image
    W, H = (int(v) for v in a.size.split("x"))
    px = np.asarray(Image.open(a.files[0]).convert("RGB").resize((W, H), Image.BICUBIC), np.uint8)
    Path(a.files[1]).write_bytes(np.array([W, H], np.int32).tobytes() + px.tobytes())
    sys.exit()

if a.cmp:
    for img in a.files:
        compare(img)
    sys.exit()

import torch
import torch.nn.functional as F
from gguf import GGUFReader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
path, img = a.files
r = GGUFReader(path)
HP = {k: f.contents() for k, f in r.fields.items() if k.startswith("clip.vision.")}
NL, D, NH, EPS = (HP["clip.vision." + k] for k in ("block_count", "embedding_length", "attention.head_count", "attention.layer_norm_epsilon"))
T = {}
for t in r.tensors:   # as f32, bf16 widened
    x, shape = np.asarray(t.data), [int(v) for v in t.shape[::-1]]
    x = (np.frombuffer(x.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32) if t.tensor_type.name == "BF16" else x.astype(np.float32)
    T[t.name] = torch.from_numpy(x.reshape(shape).copy()).to(a.dev)
stats = {}


def note(k, x):
    stats[k] = max(stats.get(k, 0.), x.abs().max().item())
    return x


def lin(x, n):
    return F.linear(x, T[n + ".weight"], T[n + ".bias"])


def ln(x, n):
    return F.layer_norm(x, (D,), T[n + ".weight"], T[n + ".bias"], EPS)


W, H = (int(v) for v in np.fromfile(img, np.int32, 2))
px = torch.from_numpy(np.fromfile(img, np.uint8, offset=8).reshape(H, W, 3)).to(a.dev).float()
ph, pw = H // 16, W // 16
x = ((px / 255 - 0.5) / 0.5).permute(2, 0, 1)[None]
x = F.conv2d(x, T["v.patch_embd.weight"], T["v.patch_embd.bias"], stride=16)
side = round(T["v.position_embd.weight"].shape[0] ** 0.5)
pos = T["v.position_embd.weight"].reshape(1, side, side, D).permute(0, 3, 1, 2)
x = x + F.interpolate(pos, scale_factor=((ph + 0.1) / side, (pw + 0.1) / side), mode="bilinear", align_corners=False)
x = x.flatten(2)[0].T   # patches in raster order

for l in range(NL):
    b = f"v.blk.{l}."
    y = ln(x, b + "ln1")
    q, k, v = (note(t, lin(y, b + f"attn_{t}")).view(-1, NH, D // NH).transpose(0, 1) for t in "qkv")
    y = torch.cat([torch.softmax(q[h] @ k[h].T * (D // NH) ** -0.5, -1) @ v[h] for h in range(NH)], -1)
    x = x + lin(note("attention", y), b + "attn_out")
    y = note("up", lin(ln(x, b + "ln2"), b + "ffn_up"))
    x = note("residual", x + lin(F.gelu(y, approximate="tanh" if a.tanh else "none"), b + "ffn_down"))

y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * T["mm.pre_norm.weight"]
y = y.T.reshape(1, D, ph, pw)
y = note("merged", F.conv2d(y, T["mm.0.weight"], T["mm.0.bias"], stride=2))
y = F.conv2d(F.gelu(y), T["mm.2.weight"], T["mm.2.bias"])[0]
y = torch.cat([y, T["v.image_newline"].reshape(-1, 1, 1).expand(-1, ph // 2, 1)], -1)
out = y.flatten(1).T.contiguous().cpu().numpy()
sfx = ".ref-tanh.f32" if a.tanh else ".ref.f32"
out.tofile(img + sfx)
print(f"{img}: {W} x {H}, {out.shape[0]} rows of {out.shape[1]} to {img}{sfx}")
if a.stats:
    print("largest |values| (f16 holds 65504):", ", ".join(f"{k} {v:.4g}" for k, v in stats.items()))
compare(img, sfx if a.tanh else ".f32")
