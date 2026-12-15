"""Write code/tt_hoptimus/samples/<name>.reference.json: the fp32 CPU reference CLS of each shipped sample tile.

    PYTHONPATH=code .venv/bin/python code/scripts/make_sample_refs.py --weights standin

The server smoke test compares a served /predict against it when the server runs the same weights.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from tt_hoptimus.host.preprocess import to_pixels
from tt_hoptimus.reference import hoptimus

SAMPLES = Path(hoptimus.__file__).resolve().parents[1] / "samples"
REVISIONS = json.loads((SAMPLES.parent / "tests" / "goldens" / "manifest.json").read_text())["revisions"]
REPOS = {"standin": "timm/vit_giant_patch14_reg4_dinov2.lvd142m", "hoptimus0": hoptimus.HOPTIMUS0_REPO}

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="standin", choices=sorted(REPOS))
a = ap.parse_args()
torch.set_num_threads(8)
model = hoptimus.build_model(weights=a.weights)
for png in sorted(SAMPLES.glob("cmu1_t*.png")):
    tile = np.asarray(Image.open(png).convert("RGB"))
    with torch.no_grad():
        cls = model(to_pixels([tile]))[0]
    ref = {"input": {"file": png.name, "sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
                     "source": "openslide-testdata CMU-1.svs (CC0-1.0)"},
           "weights": {"source": a.weights, "repo": REPOS[a.weights], "revision": REVISIONS[a.weights]},
           "backend": "cpu (timm VisionTransformer, torch.float32)", "torch": torch.__version__, "timm": timm.__version__,
           "cls": {"dim": int(cls.numel()), "norm": float(cls.norm()), "values": [float(v) for v in cls]}}
    out = png.with_suffix(".reference.json")
    out.write_text(json.dumps(ref, indent=1) + "\n")
    print(out.name, round(ref["cls"]["norm"], 4))
