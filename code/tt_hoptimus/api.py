"""Python API: tile embeddings from the fp32 CPU reference (`cpu`) or the TTNN encoder on one p150 (`tt`).

    from tt_hoptimus.api import HOptimus
    m = HOptimus(backend="tt", profile="fast")
    tiles, emb = m.embed_slide("slide.svs")   # host tiling at 0.5 mpp, (n_tiles, 1536) CLS embeddings
"""

from __future__ import annotations

import os

import torch

from tt_hoptimus.host.preprocess import to_pixels
from tt_hoptimus.reference import hoptimus
from tt_hoptimus.reference.arch import HOPTIMUS0


def state_dict(weights: str):
    """timm state dict at img_size 224: the exported stand-in file, or H-optimus-0's own pytorch_model.bin (already
    224, pos_embed 16 x 16) from $HOPTIMUS_WEIGHTS or the Hub at the pinned revision (needs an accepted gate)."""
    from tt_hoptimus.tt.weights import LazyState

    exported = hoptimus.DATA / "weights" / f"{weights}-224.safetensors"
    if exported.exists():
        return LazyState(str(exported))
    if weights != "hoptimus0":
        raise FileNotFoundError(f"{exported}: run code/scripts/export_weights.py {weights}")
    path = hoptimus.WEIGHT_FILES["hoptimus0"]
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(hoptimus.HOPTIMUS0_REPO, "pytorch_model.bin", revision=hoptimus.HOPTIMUS0_REVISION)
    return torch.load(path, map_location="cpu", weights_only=True)


class HOptimus:
    DEFAULT_REVISION = hoptimus.HOPTIMUS0_REVISION
    DEFAULT_PROFILE = "fast"

    def __init__(self, backend: str = "tt", profile: str = DEFAULT_PROFILE,
                 weights: str = os.environ.get("HOPTIMUS_WEIGHTS_SOURCE", "hoptimus0"), device=None, model=None):
        self.backend, self.profile, self.weights = backend, profile, weights
        if model is not None:  # an already built reference module (tests)
            self._cpu = model
        elif backend == "cpu":
            self._cpu = hoptimus.build_model(weights=weights)
        elif backend == "tt":
            from tt_hoptimus.tt.model import TtHOptimus
            from tt_hoptimus.tt.profiles import PROFILES

            self._tt = TtHOptimus(device, state_dict(weights), PROFILES[profile])
        else:
            raise ValueError(f"backend {backend!r}: expected cpu or tt")

    @torch.no_grad()
    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """(N, 3, 224, 224) normalised pixels -> (N, 1536) fp32 CLS embeddings."""
        if pixels.shape[1:] != (3, HOPTIMUS0.img, HOPTIMUS0.img):
            raise ValueError(f"pixels {tuple(pixels.shape)}: expected (N, 3, 224, 224)")
        if self.backend == "cpu" or hasattr(self, "_cpu"):
            out = self._cpu(pixels.float())
        else:
            out = self._tt.encode(pixels)
        if not torch.isfinite(out).all():
            raise FloatingPointError("non-finite embedding")
        return out

    def embed_tiles(self, tiles) -> torch.Tensor:
        """List of 224 x 224 x 3 uint8 RGB tiles at 0.5 mpp -> (N, 1536)."""
        return self.embed(to_pixels(tiles))

    def embed_slide(self, path: str, batch_size: int = 32, min_tissue: float = 0.5):
        import tiffslide

        from tt_hoptimus.host.slide import batches, tile_grid

        slide = tiffslide.TiffSlide(path)
        grid = tile_grid(slide, min_tissue=min_tissue)
        out = [self.embed(px) for _, px in batches(slide, grid, grid.tiles, batch_size)]
        return grid.tiles, torch.cat(out) if out else torch.zeros(0, HOPTIMUS0.dim)
