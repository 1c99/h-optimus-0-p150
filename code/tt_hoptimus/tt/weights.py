"""Host-side (no ttnn) weight layout for the device graph, from a timm state dict of the H-optimus-0 VisionTransformer.

The math is `tt_med_common.vit_weights` (vendored under `tt_hoptimus._vendor`): patch rows for a one-matmul patch
embed, the additive embedding table and LayerScale folded into proj and fc2 in fp32. This module maps H-optimus-0's
timm key names onto it: 4 register tokens between CLS and the patches, neither with a positional embedding (timm
`no_embed_class=True`), a fused qkv, and the SwiGLU fc1 split into its x1 (SiLU) and x2 (gate) halves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tt_hoptimus._vendor.tt_med_common import vit_weights as vw
from tt_hoptimus.reference.arch import HOPTIMUS0, Arch

MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc1g_w", "fc2_w")
# Upload order of a block's tensors; the perturbed negative control draws its noise in this order.
BLOCK_KEYS = ("norm1_w", "norm1_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "norm2_w", "norm2_b", "fc2_w", "fc2_b",
              "fc1_w", "fc1_b", "fc1g_w", "fc1g_b")


def im2col(pixels: torch.Tensor, arch: Arch = HOPTIMUS0) -> torch.Tensor:
    """(B, 3, 224, 224) -> (B, 261, 608) fp32: rows 0..4 zero (CLS + registers), then the 14x14x3 patches in conv order."""
    return vw.patch_columns(pixels, arch.patch, prefix=arch.prefix)


def embed_tables(sd: dict, arch: Arch = HOPTIMUS0) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, D) and the additive table (261, D): CLS, registers, then pos_embed + conv bias."""
    prefix = torch.cat([sd["cls_token"][0], sd["reg_token"][0]])
    table = vw.embed_table(sd["pos_embed"][0], sd["patch_embed.proj.bias"], prefix)
    return vw.patch_embed_weight(sd["patch_embed.proj.weight"]), table


def block_tensors(sd: dict, i: int, arch: Arch = HOPTIMUS0) -> dict[str, torch.Tensor]:
    """fp32 weights of block i in ttnn.linear layout (in, out), LayerScale folded into proj and fc2 before rounding."""
    pair = lambda n: (sd[f"blocks.{i}.{n}.weight"], sd[f"blocks.{i}.{n}.bias"])  # noqa: E731
    out = vw.block_tensors(norm1=pair("norm1"), qkv=pair("attn.qkv"), proj=pair("attn.proj"),
                           ls1=sd[f"blocks.{i}.ls1.gamma"], norm2=pair("norm2"), fc1=pair("mlp.fc1"),
                           fc2=pair("mlp.fc2"), ls2=sd[f"blocks.{i}.ls2.gamma"],
                           swiglu_hidden=arch.mlp_hidden if arch.mlp == "swiglu" else None)
    return {k: out[k] for k in BLOCK_KEYS if k in out}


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
