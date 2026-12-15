#!/usr/bin/env python3
"""Render media/ from the shipped sample tiles through the Python API, and write media/ATTRIBUTION.md.

    python code/scripts/make_demo.py --backend cpu --weights standin          # any machine
    python code/scripts/make_demo.py --backend tt --profile fast --weights standin   # needs ttnn and a device

One image: the three CC0 sample tiles and the cosine similarity of their CLS embeddings (a 3 x 3 matrix). Pillow and
numpy only. Nothing under media/ ships until a render on the real weights replaces the stand-in one.
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "code" / "tt_hoptimus" / "samples"
MEDIA = REPO / "media"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="cpu", choices=("tt", "cpu"))
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--weights", default="standin")
    a = ap.parse_args()
    from tt_hoptimus.api import HOptimus

    tiles = [np.asarray(Image.open(SAMPLES / f"cmu1_t{i}.png").convert("RGB")) for i in range(3)]
    ctx = contextlib.nullcontext()
    if a.backend == "tt":
        from tt_hoptimus.tt.device import open_p150

        ctx = open_p150()
    with ctx as dev:
        cls = HOptimus(backend=a.backend, profile=a.profile, weights=a.weights, device=dev).embed_tiles(tiles).numpy()
    cls /= np.linalg.norm(cls, axis=1, keepdims=True)
    sim = cls @ cls.T
    canvas = Image.new("RGB", (3 * 232 + 8, 232 + 80), "white")
    d = ImageDraw.Draw(canvas)
    for i, t in enumerate(tiles):
        canvas.paste(Image.fromarray(t), (8 + 232 * i, 8))
    d.text((8, 240), "CLS cosine: " + "  ".join(f"t{i}-t{j} {sim[i, j]:.3f}" for i in range(3) for j in range(i + 1, 3)),
           fill="black")
    d.text((8, 260), f"H-optimus-0 tile encoder, {a.backend} backend, weights {a.weights}; research use only",
           fill="black")
    MEDIA.mkdir(exist_ok=True)
    dest = MEDIA / f"hoptimus_tiles_{a.backend}_{a.weights}.png"
    canvas.save(dest, optimize=True)
    (MEDIA / "ATTRIBUTION.md").write_text(f"""# media/: sources and licences

`{dest.name}`: written by `code/scripts/make_demo.py --backend {a.backend} --weights {a.weights}` on
{time.strftime('%Y-%m-%d', time.gmtime())} from the three shipped sample tiles (`code/tt_hoptimus/samples/cmu1_t{{0,1,2}}.png`,
cut from openslide-testdata CMU-1.svs, CC0-1.0), unchanged, with the CLS cosine of this package's output below them.
Released under CC0-1.0 like the slide.

Research use only. These images are not for diagnosis.
""")
    print("wrote", dest)


if __name__ == "__main__":
    main()
