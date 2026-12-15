"""One table for the H-optimus-0 tile encoder: the reference, the weight mapping and the device graph read only this.

Sources: refs/upstream/bioptimus_releases_v0_README.md (g/14, 4 registers, 40 blocks, 24 heads, dim 1536, 224 px at
0.5 mpp) and refs/upstream/hf_README_b145cc1e.md (timm, init_values=1e-5, normalisation, output (1, 1536)).
`mlp` is the timm default for `vit_giant_patch14_reg4_dinov2` (SwiGLU) and is unconfirmed until the gated config.json
can be read; `gelu` is kept as the alternative the parameter count cannot rule out.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Arch:
    timm_name: str
    img: int
    patch: int
    dim: int
    depth: int
    heads: int
    reg_tokens: int
    mlp: str  # "swiglu": fc1 -> [x1 | x2], silu(x1) * x2, fc2; "gelu": fc1, gelu, fc2
    mlp_hidden: int  # width of the fc2 input
    ln_eps: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    mpp: float

    @property
    def grid(self) -> int:
        return self.img // self.patch

    @property
    def prefix(self) -> int:
        return 1 + self.reg_tokens

    @property
    def tokens(self) -> int:
        return self.prefix + self.grid * self.grid

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


HOPTIMUS0 = Arch(timm_name="vit_giant_patch14_reg4_dinov2", img=224, patch=14, dim=1536, depth=40, heads=24,
                 reg_tokens=4, mlp="swiglu", mlp_hidden=4096, ln_eps=1e-6,
                 mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517), mpp=0.5)
