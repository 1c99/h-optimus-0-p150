"""H-optimus-0 tile encoder in TTNN on one Blackhole p150: device patch embed, 40 ViT-g blocks, final LayerNorm.

Copy-and-adapt of rad-dino-p150 `tt_rad_dino/tt/model.py` (Apache-2.0), itself built on tt-metal v0.81.0-rc1
`models/experimental/depth_anything_v2/tt/model_def.py` `vit_layer` (LN -> fused QKV -> split heads -> SDPA ->
concat heads -> proj). Kept: logical-length token tensor (261 tokens, tile-padded to 288; SDPA masks the 27 pad keys
from the logical length, as RAD-DINO's poison test showed for 1370 -> 1376), LayerScale folded into proj / fc2, patch
embed as one matmul on an im2col plus a constant table. Changed: CLS + 4 registers in the table, SwiGLU MLP
(silu(fc1 x) * fc1g x), a block range so a 40-block tile can run on the simulator in parts, batch of B tiles.
"""

from __future__ import annotations

import math

import torch

import ttnn

from tt_hoptimus.reference.arch import HOPTIMUS0, Arch
from tt_hoptimus.tt.profiles import Kernel, Profile
from tt_hoptimus.tt.weights import MATMUL_WEIGHTS, block_tensors, embed_tables, im2col, swiglu_pairs


def kernel_config(k: Kernel | None):
    if k is None:
        return None
    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, k.fidelity), math_approx_mode=k.approx,
                                            fp32_dest_acc_en=k.fp32_acc, packer_l1_acc=True)


class TtHOptimus:
    """Device-resident weights of blocks [start, stop) for one profile. `embed` / `final_norm` need with_ends=True."""

    def __init__(self, device, sd, profile: Profile, arch: Arch = HOPTIMUS0, start: int = 0, stop: int | None = None,
                 with_ends: bool = True, perturb: float = 0.0):
        self.device, self.profile, self.arch = device, profile, arch
        self.start, self.stop = start, arch.depth if stop is None else stop
        self.mm, self.ln, self.sdpa = (kernel_config(profile.matmul), kernel_config(profile.layernorm),
                                       kernel_config(profile.sdpa))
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
        self.grid = grid = device.compute_with_storage_grid_size()
        # One q and one k chunk over the whole padded sequence (288). 64-token chunks lose accuracy once one call holds
        # more than 4 tiles, which forced batch slices of 4; one chunk keeps the accuracy of the slices at any batch.
        seq = -(-arch.tokens // 32) * 32
        self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=seq, k_chunk_size=seq,
                                              exp_approx_mode=False)

    def upload_tokens(self, x: torch.Tensor):
        return ttnn.from_torch(x.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def embed(self, pixels: torch.Tensor):
        cols = ttnn.from_torch(im2col(pixels, self.arch), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        out = self.embed_cols(cols)
        ttnn.deallocate(cols)
        return out

    def embed_cols(self, cols):
        """Device im2col columns (kept) -> token tensor."""
        x = ttnn.linear(cols, self.embed_w, compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        out = ttnn.add(x, self.embed_table)
        ttnn.deallocate(x)
        return out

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
        a, p = self.arch, self.blocks[i]
        h = ttnn.layer_norm(x, weight=p["norm1_w"], bias=p["norm1_b"], epsilon=a.ln_eps, compute_kernel_config=self.ln)
        qkv = self.linear(h, p, "qkv")
        ttnn.deallocate(h)
        if self.poison_pad is not None:
            qkv = ttnn.fill_implicit_tile_padding(qkv, self.poison_pad)
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=a.heads, transpose_key=False)
        ttnn.deallocate(qkv)
        ctx = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=a.head_dim ** -0.5,
                                                            program_config=self.sdpa_pc, compute_kernel_config=self.sdpa)
        for t in (q, k, v):
            ttnn.deallocate(t)
        ctx = ttnn.transformer.concatenate_heads(ctx)
        attn = self.linear(ctx, p, "proj")
        ttnn.deallocate(ctx)
        x = ttnn.add(x, attn)
        h = ttnn.layer_norm(x, weight=p["norm2_w"], bias=p["norm2_b"], epsilon=a.ln_eps, compute_kernel_config=self.ln)
        h1 = self.linear(h, p, "fc1", fuse_swiglu=a.mlp == "swiglu")
        if a.mlp != "swiglu":
            g = ttnn.gelu(h1)
            ttnn.deallocate(h1)
            h1 = g
        ttnn.deallocate(h)
        mlp = self.linear(h1, p, "fc2")
        ttnn.deallocate(h1)
        out = ttnn.add(x, mlp)
        ttnn.deallocate(x)
        if branches is not None:
            branches[f"block{i:02d}.attn"], branches[f"block{i:02d}.mlp"] = to_host(attn), to_host(mlp)
        ttnn.deallocate(attn)
        ttnn.deallocate(mlp)
        return out

    def linear(self, x, p: dict, name: str, fuse_swiglu: bool = False):
        """x @ p[name_w] + p[name_b] in bf16. minimal_matmul with its own blocking was chosen over ttnn.linear for
        speed during development. The fused SwiGLU gets an explicit blocking, which ran faster than its own choice.
        Only M_block changes with the batch: a different N_block (8 at batch 1, 4 above) gives tile 0 of a batch of 8 other bits than alone."""
        cfg = None
        if fuse_swiglu:
            shape = x.padded_shape
            m_tiles = math.prod(shape[i] for i in range(len(shape) - 1)) // 32
            cfg = ttnn.MinimalMatmulConfig(M_block_size=1 if m_tiles <= self.grid.x else 4, K_block_size=8,
                                           N_block_size=8, subblock_h=1, subblock_w=4,
                                           compute_with_storage_grid_size=self.grid)
        return ttnn.experimental.minimal_matmul(x, p[f"{name}_w"], bias_tensor=p[f"{name}_b"], config=cfg,
                                                compute_kernel_config=self.mm, dtype=ttnn.bfloat16,
                                                fuse_swiglu=fuse_swiglu)

    def final_norm(self, x):
        a = self.arch
        return ttnn.layer_norm(x, weight=self.norm_w, bias=self.norm_b, epsilon=a.ln_eps, compute_kernel_config=self.ln)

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


def to_host(t) -> torch.Tensor:
    out = ttnn.to_torch(t).float()
    return out.reshape(-1, out.shape[-2], out.shape[-1])
