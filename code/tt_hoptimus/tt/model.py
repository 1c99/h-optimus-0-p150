"""H-optimus-0 tile encoder in TTNN on one Blackhole p150: device patch embed, 40 ViT-g blocks, final LayerNorm.

Built like the RAD-DINO port (Apache-2.0), whose block follows tt-metal v0.81.0-rc1
`models/experimental/depth_anything_v2/tt/model_def.py` `vit_layer` (LN -> fused QKV -> split heads -> SDPA ->
concat heads -> proj). Kept: logical-length token tensor (261 tokens, tile-padded to 288; SDPA masks the 27 pad keys
from the logical length, as RAD-DINO's poison test showed for 1370 -> 1376), and the host weight layout of
`tt_med_common.vit_weights` (LayerScale folded into proj / fc2, patch embed as one matmul on patch rows plus a
constant table; mapped in `tt_hoptimus.tt.weights`). Changed: CLS + 4 registers in the table, SwiGLU MLP
(silu(fc1 x) * fc1g x), a block range so a 40-block tile can run on the simulator in parts, batch of B tiles.
The block itself is the shared `tt_med_common.vit.ViTBlock` (vendored under `tt_hoptimus._vendor`, `spec` below);
this module keeps the weight upload, the block range and the forward.
"""

from __future__ import annotations

import torch

import ttnn

from tt_hoptimus.reference.arch import HOPTIMUS0, Arch
from tt_hoptimus._vendor.tt_med_common.vit import Profile, ViTBlock, ViTSpec, swiglu_pairs, to_host
from tt_hoptimus.tt.weights import MATMUL_WEIGHTS, block_tensors, embed_tables, im2col


def spec(arch: Arch) -> ViTSpec:
    """The shared block for this arch: minimal_matmul (it ran faster than ttnn.linear during development), the
    fused SwiGLU when arch.mlp says so, bf16 residual, and one q and one k chunk over the whole padded sequence (288):
    64-token chunks lose accuracy once one call holds more than 4 tiles, which forced batch slices of 4; one chunk
    keeps the accuracy of the slices at any batch."""
    return ViTSpec(heads=arch.heads, head_dim=arch.head_dim, ln_eps=arch.ln_eps, tokens=arch.tokens, mlp=arch.mlp,
                   matmul="minimal")


class TtHOptimus:
    """Device-resident weights of blocks [start, stop) for one profile. `embed` / `final_norm` need with_ends=True."""

    def __init__(self, device, sd, profile: Profile, arch: Arch = HOPTIMUS0, start: int = 0, stop: int | None = None,
                 with_ends: bool = True, perturb: float = 0.0):
        self.device, self.profile, self.arch = device, profile, arch
        self.start, self.stop = start, arch.depth if stop is None else stop
        self.vit = ViTBlock(device, spec(arch), profile)
        self.poison_pad: float | None = None  # test hook: fill the tile-pad rows of qkv with this value
        gen = torch.Generator().manual_seed(1234)

        def noisy(t: torch.Tensor, name: str) -> torch.Tensor:
            if perturb and name in MATMUL_WEIGHTS:  # negative control: relative Gaussian noise on matmul weights
                return t + perturb * t.std() * torch.randn(t.shape, generator=gen)
            return t

        def up(t: torch.Tensor, dtype=ttnn.bfloat16, name: str = ""):
            t = noisy(t, name)
            t = t if t.dim() > 1 else t[None]
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        def block_weights(i: int) -> dict:
            host = {k: noisy(v, k) for k, v in block_tensors(sd, i, arch).items()}
            if arch.mlp == "swiglu":  # one fused matmul, silu(h @ fc1) * (h @ fc1g); tile-wise, so rounding is unchanged
                host["fc1_w"] = swiglu_pairs(host["fc1_w"], host.pop("fc1g_w"))
                host["fc1_b"] = swiglu_pairs(host["fc1_b"][None], host.pop("fc1g_b")[None])[0]
            return {k: up(v, getattr(ttnn, profile.dtype_of(k)) if k in MATMUL_WEIGHTS else ttnn.bfloat16)
                    for k, v in host.items()}

        if with_ends:
            w, table = embed_tables(sd, arch)
            self.embed_w = up(w, getattr(ttnn, profile.embed_weight_dtype))
            self.embed_table = up(table[None])
            self.norm_w, self.norm_b = up(sd["norm.weight"].float()), up(sd["norm.bias"].float())
        self.blocks = {i: block_weights(i) for i in range(self.start, self.stop)}

    def upload_tokens(self, x: torch.Tensor):
        return ttnn.from_torch(x.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def embed(self, pixels: torch.Tensor):
        cols = ttnn.from_torch(im2col(pixels, self.arch), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        out = self.embed_cols(cols)
        ttnn.deallocate(cols)
        return out

    def embed_cols(self, cols):
        """Device im2col columns (kept) -> token tensor."""
        return self.vit.embed(cols, self.embed_w, self.embed_table)

    def encode_cols(self, cols):
        """Device im2col columns (kept) -> device CLS rows of the final LayerNorm, (B, 1, D). The traced graph."""
        x, _ = self.run(self.embed_cols(cols))
        y = self.final_norm(x)
        ttnn.deallocate(x)
        cls = ttnn.slice(y, [0, 0, 0], [y.shape[0], 1, y.shape[2]])
        ttnn.deallocate(y)
        return cls

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, 224, 224) normalised pixels -> (B, D) fp32 CLS embeddings, eager."""
        cols = ttnn.from_torch(im2col(pixels, self.arch), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        cls = self.encode_cols(cols)
        ttnn.deallocate(cols)
        out = ttnn.to_torch(cls).float()
        ttnn.deallocate(cls)
        return out.reshape(pixels.shape[0], -1, out.shape[-1])[:, 0]

    def block(self, i: int, x, branches: dict | None = None):
        return self.vit(self.blocks[i], x, poison_pad=self.poison_pad, branches=branches, name=f"block{i:02d}")

    def final_norm(self, x):
        return self.vit.final_norm(x, self.norm_w, self.norm_b)

    def run(self, x, capture: bool = False, on_block=None) -> tuple[object, dict[str, torch.Tensor]]:
        """Blocks [start, stop) on device tokens x (consumed). Returns (device output, host stages if capture)."""
        stages: dict[str, torch.Tensor] = {}
        for i in range(self.start, self.stop):
            y = self.block(i, x, stages if capture else None)
            ttnn.deallocate(x)
            x = y
            if capture:
                stages[f"block{i:02d}"] = to_host(x)
            if on_block:
                on_block(i, stages)
        return x, stages

