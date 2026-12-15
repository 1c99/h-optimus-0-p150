"""fp32 CPU reference: the timm VisionTransformer H-optimus-0 is published as, plus per-stage capture for goldens.

Weights (see LICENSES.md):
  hoptimus0  bioptimus/H-optimus-0 @ HOPTIMUS0_REVISION, pytorch_model.bin (gated; path in $HOPTIMUS_WEIGHTS).
  standin    timm/vit_giant_patch14_reg4_dinov2.lvd142m @ STANDIN_REVISION, model.safetensors: the same timm
             architecture with natural-image DINOv2 weights, pos_embed resampled 37x37 -> 16x16 by timm's
             checkpoint filter. Used for every number until the gate is accepted.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from tt_hoptimus.reference.arch import HOPTIMUS0, Arch

HOPTIMUS0_REPO, HOPTIMUS0_REVISION = "bioptimus/H-optimus-0", "b145cc1e6c6b30d3251aa8b1f844e6974188a743"
STANDIN_REPO, STANDIN_REVISION = "timm/vit_giant_patch14_reg4_dinov2.lvd142m", "6994d74074a8f74e220de3f403dc49dd5d8ae704"
TIMM_VERSION = "1.0.15"
ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("HOPTIMUS_DATA", ROOT / "data"))
WEIGHT_FILES = {"hoptimus0": os.environ.get("HOPTIMUS_WEIGHTS", str(DATA / "weights/h-optimus-0/pytorch_model.bin")),
                "standin": str(DATA / "weights/dinov2-g14-reg4/model.safetensors")}


def build_model(arch: Arch = HOPTIMUS0, weights: str | None = None, init: bool = True) -> torch.nn.Module:
    """timm model with H-optimus-0's create_model arguments; `weights` is None (random init) or a WEIGHT_FILES key.
    init=False leaves the parameters uninitialised (shape checks only)."""
    import timm
    from timm.layers import SwiGLUPacked

    kw = dict(img_size=arch.img, patch_size=arch.patch, embed_dim=arch.dim, depth=arch.depth, num_heads=arch.heads,
              reg_tokens=arch.reg_tokens, no_embed_class=True, init_values=1e-5, dynamic_img_size=False,
              num_classes=0, global_pool="token", weight_init="" if init else "skip")
    if arch.mlp == "swiglu":
        kw.update(mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU, mlp_ratio=2 * arch.mlp_hidden / arch.dim)
    else:
        kw.update(mlp_ratio=arch.mlp_hidden / arch.dim)
    if weights is None:
        m = timm.models.VisionTransformer(**kw)
    elif weights == "standin":
        if arch != HOPTIMUS0:
            raise ValueError("the stand-in checkpoint only fits the full arch")
        m = timm.create_model(arch.timm_name + ".lvd142m", pretrained=True, img_size=arch.img, init_values=1e-5,
                              dynamic_img_size=False, num_classes=0,
                              pretrained_cfg_overlay={"file": WEIGHT_FILES["standin"]})
    elif weights == "hoptimus0":
        m = timm.models.VisionTransformer(**kw)
        sd = torch.load(WEIGHT_FILES["hoptimus0"], map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
    else:
        raise KeyError(weights)
    return m.eval().float()


@torch.no_grad()
def randomize_(m: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Random weights with trained-like scales: LayerScale ~ U(0.05, 0.5) instead of 1e-5, so every branch counts."""
    g = torch.Generator().manual_seed(seed)
    for name, p in m.named_parameters():
        if name.endswith(".gamma"):
            p.copy_(0.05 + 0.45 * torch.rand(p.shape, generator=g))
        elif name.endswith(("cls_token", "reg_token", "pos_embed")):
            p.copy_(0.5 * torch.randn(p.shape, generator=g))
        elif p.dim() >= 2:
            p.copy_(torch.randn(p.shape, generator=g) / p[0].numel() ** 0.5)
        elif "norm" in name and name.endswith(".weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
        else:
            p.copy_(0.02 * torch.randn(p.shape, generator=g))
    return m


@torch.no_grad()
def stages(m: torch.nn.Module, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every stage the device gates: embeddings, per block the two LayerScaled branches and the output, final_norm, cls."""
    out = {}
    x = m.norm_pre(m._pos_embed(m.patch_embed(pixels.float())))
    out["embeddings"] = x
    for i, b in enumerate(m.blocks):
        a = b.ls1(b.attn(b.norm1(x)))
        x = x + a
        f = b.ls2(b.mlp(b.norm2(x)))
        x = x + f
        out[f"block{i:02d}.attn"], out[f"block{i:02d}.mlp"], out[f"block{i:02d}"] = a, f, x
    y = m.norm(x)
    out["final_norm"] = y
    out["cls"] = m.forward_head(y)
    return out
