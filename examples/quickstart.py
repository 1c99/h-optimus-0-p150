#!/usr/bin/env python3
"""Quickstart: the model card's Python snippet on the shipped sample tile.

    pip install -e .                       # once, from the repo root; the tt backend also needs ttnn (tt-metal)
    python examples/quickstart.py [tile.png] [--backend tt|cpu] [--profile fast|accurate] [--weights hoptimus0|standin]

Writes examples/output/quickstart.json: the CLS embedding of one 224 x 224 tile at 0.5 mpp. The default input is the
shipped CC0 sample code/tt_hoptimus/samples/cmu1_t0.png (cut from openslide-testdata CMU-1.svs). `--backend cpu`
runs the fp32 CPU reference on any machine. The default weights are the gated bioptimus/H-optimus-0 (access must be
granted on the Hub); `--weights standin` uses the exported stand-in file instead.
"""
import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("tile", nargs="?", default=str(REPO / "code" / "tt_hoptimus" / "samples" / "cmu1_t0.png"))
ap.add_argument("--backend", default="tt", choices=("tt", "cpu"))
ap.add_argument("--profile", default="accurate", choices=("fast", "accurate"))
ap.add_argument("--weights", default="hoptimus0")
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# --- the model card snippet --------------------------------------------------------------------------------------
from tt_hoptimus.api import HOptimus
from tt_hoptimus.tt.device import open_p150

tile = np.asarray(Image.open(args.tile).convert("RGB"))          # 224 x 224 RGB at 0.5 microns per pixel
with open_p150() if args.backend == "tt" else contextlib.nullcontext() as device:
    model = HOptimus(backend=args.backend, profile=args.profile, weights=args.weights, device=device)
    cls = model.embed_tiles([tile])[0]                            # (1536,) fp32 CLS embedding
print(cls[:4], float(cls.norm()))
# ------------------------------------------------------------------------------------------------------------------

(out_dir / "quickstart.json").write_text(json.dumps({"backend": args.backend, "profile": args.profile,
                                                     "weights": args.weights, "cls_norm": float(cls.norm()),
                                                     "cls": cls.tolist()}) + "\n")
print(f"-> {out_dir / 'quickstart.json'}")
