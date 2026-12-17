# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


Three 224 x 224 RGB tiles at 0.5 microns per pixel and what the fp32 CPU reference returns for each. The server smoke
test, the trace and end-to-end device tests and `examples/quickstart.py` read them.

| file | source | licence | sha256 |
|---|---|---|---|
| `cmu1_t0.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 31136, y 9184 | CC0-1.0 | `a59c8b8519ffcbd760860fedd6027f5a7b61f22d8c6e92b2abdd4860dc752e57` |
| `cmu1_t1.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 11872, y 15680 | CC0-1.0 | `a6e6580e941c8b90195615ca165d6ac39c10302c389a1551db35eba330ae40a1` |
| `cmu1_t2.png` | openslide-testdata `CMU-1.svs`, level 0, tile at x 3136, y 22624 | CC0-1.0 | `f8c984f57878a83b00c294295a227f231ad0dc8f4d6e1485b5dcc71aab97e44a` |

The host slide pipeline (Otsu tissue mask, 0.5 mpp grid) cut the tiles from the slide; `code/scripts/make_goldens.py`
wrote them. No pixels were changed after the cut.

Each `<name>.reference.json` holds the 1536-value CLS embedding of the fp32 CPU reference (timm 1.0.15) on the
stand-in weights `timm/vit_giant_patch14_reg4_dinov2.lvd142m` (the same architecture; the H-optimus-0 weights are
gated), written by `code/scripts/make_sample_refs.py`. The smoke test compares a served `/predict` against it only
when the server runs the same weights.

Research use only. These samples and outputs are not for diagnosis.
