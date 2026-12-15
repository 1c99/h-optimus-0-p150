"""Per-stage fp32 goldens for sample tiles cut from one WSI by the host pipeline.

  python code/scripts/make_goldens.py data/wsi/CMU-1.svs --weights standin
Writes code/tt_hoptimus/samples/<name>.png (the 224 px tile, CC0 like the slide), the tensors to
data/goldens/<name>.<weights>.safetensors and their sha256 to code/tt_hoptimus/tests/goldens/manifest.json.
Samples: the tissue tiles at 1/4, 1/2 and 3/4 of the grid order, so they spread across the slide.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tiffslide
import torch
from PIL import Image
from safetensors.torch import save_file

from tt_hoptimus import goldens
from tt_hoptimus.host.preprocess import to_pixels
from tt_hoptimus.host.slide import read_tile, tile_grid
from tt_hoptimus.reference import hoptimus

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("slide")
ap.add_argument("--weights", default="standin")
args = ap.parse_args()
slide = tiffslide.TiffSlide(args.slide)
grid = tile_grid(slide)
picks = [grid.tiles[int(len(grid.tiles) * q)] for q in (0.25, 0.5, 0.75)]
model = hoptimus.build_model(weights=args.weights)
manifest = json.loads(goldens.MANIFEST.read_text()) if goldens.MANIFEST.exists() else {"samples": []}
by_key = {(s["name"], s["weights"]): s for s in manifest["samples"]}
goldens.tensor_dir().mkdir(parents=True, exist_ok=True)
for k, tile in enumerate(picks):
    name = f"cmu1_t{k}"
    rgb = read_tile(slide, grid, tile)
    png = ROOT / "code" / "tt_hoptimus" / "samples" / f"{name}.png"
    Image.fromarray(rgb).save(png)
    px = to_pixels([np.asarray(Image.open(png).convert("RGB"))])
    s = hoptimus.stages(model, px)
    s["input"] = px
    s = {k2: v.clone().contiguous() for k2, v in s.items()}
    path = goldens.tensor_dir() / f"{name}.{args.weights}.safetensors"
    save_file(s, str(path))
    by_key[(name, args.weights)] = {
        "name": name, "weights": args.weights, "file": path.name, "file_sha256": goldens.sha256(path),
        "png_sha256": goldens.sha256(png), "slide": Path(args.slide).name, "x": tile.x, "y": tile.y,
        "tissue": round(tile.tissue, 4), "stages": len(s), "cls_norm": float(s["cls"].norm())}
    print(name, tile, path.stat().st_size // 2**20, "MiB", flush=True)
manifest = {"slide_sha256": json.loads((ROOT / "eval/slide/CMU-1.json").read_text())["sha256"],
            "revisions": {"hoptimus0": hoptimus.HOPTIMUS0_REVISION, "standin": hoptimus.STANDIN_REVISION},
            "timm": hoptimus.TIMM_VERSION, "samples": sorted(by_key.values(), key=lambda e: (e["weights"], e["name"]))}
goldens.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
