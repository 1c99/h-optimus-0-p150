"""Host-side (no ttnn) weight layout for the device graph, from a timm state dict of the H-optimus-0 VisionTransformer.

Adapted from rad-dino-p150 `tt_rad_dino/tt/model.py` (`im2col`, `embed_tables`, `block_tensors`; Apache-2.0), which
took them from the Depth Anything 3 p150 package. Changes for H-optimus-0: 4 register tokens between CLS and the
patches with no positional embedding (timm `no_embed_class=True`), timm key names, fused qkv, and the SwiGLU fc1 split
into its x1 (SiLU) and x2 (gate) halves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tt_hoptimus.reference.arch import HOPTIMUS0, Arch

TILE = 32
MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc1g_w", "fc2_w")


def patch_k(arch: Arch) -> tuple[int, int]:
    k = 3 * arch.patch * arch.patch
    return k, -(-k // TILE) * TILE


def im2col(pixels: torch.Tensor, arch: Arch = HOPTIMUS0) -> torch.Tensor:
    """(B, 3, 224, 224) -> (B, 261, 608) fp32: rows 0..4 zero (CLS + registers), then the 14x14x3 patches in conv order."""
    b, g, p = pixels.shape[0], arch.grid, arch.patch
    k, kp = patch_k(arch)
    cols = pixels.float().reshape(b, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, k)
    out = torch.zeros(b, arch.tokens, kp)
    out[:, arch.prefix:, :k] = cols
    return out


def embed_tables(sd: dict, arch: Arch = HOPTIMUS0) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, D) and the additive table (261, D): CLS, registers, then pos_embed + conv bias."""
    k, kp = patch_k(arch)
    w = torch.zeros(kp, arch.dim)
    w[:k] = sd["patch_embed.proj.weight"].float().reshape(arch.dim, k).T
    table = torch.cat([sd["cls_token"].float()[0], sd["reg_token"].float()[0],
                       sd["pos_embed"].float()[0] + sd["patch_embed.proj.bias"].float()])
    return w, table


def block_tensors(sd: dict, i: int, arch: Arch = HOPTIMUS0) -> dict[str, torch.Tensor]:
    """fp32 weights of block i in ttnn.linear layout (in, out), LayerScale folded into proj and fc2 before rounding."""
    f = lambda n: sd[f"blocks.{i}.{n}"].float()  # noqa: E731
    l1, l2 = f("ls1.gamma"), f("ls2.gamma")
    fc1_w, fc1_b = f("mlp.fc1.weight"), f("mlp.fc1.bias")
    out = {
        "norm1_w": f("norm1.weight"), "norm1_b": f("norm1.bias"),
        "qkv_w": f("attn.qkv.weight").T.contiguous(), "qkv_b": f("attn.qkv.bias"),
        "proj_w": (f("attn.proj.weight").T * l1).contiguous(), "proj_b": f("attn.proj.bias") * l1,
        "norm2_w": f("norm2.weight"), "norm2_b": f("norm2.bias"),
        "fc2_w": (f("mlp.fc2.weight").T * l2).contiguous(), "fc2_b": f("mlp.fc2.bias") * l2,
    }
    if arch.mlp == "swiglu":
        h = arch.mlp_hidden
        out.update(fc1_w=fc1_w[:h].T.contiguous(), fc1_b=fc1_b[:h], fc1g_w=fc1_w[h:].T.contiguous(), fc1g_b=fc1_b[h:])
    else:
        out.update(fc1_w=fc1_w.T.contiguous(), fc1_b=fc1_b)
    return out


def swiglu_pairs(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """(K, N) gate and up -> (K, 2N) with column tiles [gate_0, up_0, gate_1, up_1, ...], the weight (and bias) layout
    of ttnn.experimental.minimal_matmul(fuse_swiglu=True), which returns silu(gate) * up."""
    k, n = gate.shape
    return torch.stack([gate.reshape(k, n // TILE, TILE), up.reshape(k, n // TILE, TILE)], dim=2).reshape(k, 2 * n)


def host_block(p: dict, x: torch.Tensor, arch: Arch = HOPTIMUS0) -> torch.Tensor:
    """The device block's math in fp32 torch, on the folded tensors (sim probes compare against it)."""
    h = F.layer_norm(x, (arch.dim,), p["norm1_w"], p["norm1_b"], arch.ln_eps)
    q, k, v = (h @ p["qkv_w"] + p["qkv_b"]).reshape(x.shape[0], -1, 3, arch.heads, arch.head_dim).permute(2, 0, 3, 1, 4)
    ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
    x = x + ctx @ p["proj_w"] + p["proj_b"]
    h = F.layer_norm(x, (arch.dim,), p["norm2_w"], p["norm2_b"], arch.ln_eps)
    if arch.mlp == "swiglu":
        m = F.silu(h @ p["fc1_w"] + p["fc1_b"]) * (h @ p["fc1g_w"] + p["fc1g_b"])
    else:
        m = F.gelu(h @ p["fc1_w"] + p["fc1_b"])
    return x + m @ p["fc2_w"] + p["fc2_b"]


class LazyState:
    """Read-on-demand view of a safetensors state dict (a 4.5 GB fp32 file; a 10-block part needs about a quarter)."""

    def __init__(self, path: str):
        from safetensors import safe_open

        self._f = safe_open(path, framework="pt")

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._f.get_tensor(name)

    def keys(self):
        return self._f.keys()
