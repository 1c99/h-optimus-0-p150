# Python API: H-optimus-0 (bioptimus/H-optimus-0) on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a slide pipeline, a notebook, a feature-extraction job). You do not need the HTTP server: the server calls `HOptimus.embed_tiles` on one tile per request.

## Install

The `tt` backend needs an environment that already has `ttnn` (a tt-metal `python_env` at `18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). The `cpu` backend needs only PyTorch and timm. From the root of the model repository (the directory that holds `pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test,eval]"    # + the HTTP server, the tests and the parquet reader of the e2e tiles
```

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_hoptimus.server.app`, see `SERVING.md`) | `server` |
| host tests (no device): `python -m pytest -q code/tt_hoptimus/tests -m "not device"` | `server,test` |
| device tests: `python -m pytest -q -m device code/tt_hoptimus/tests` | `test,eval` |

## Quickstart

```python
import numpy as np
from PIL import Image
from tt_hoptimus.api import HOptimus
from tt_hoptimus.tt.device import open_p150

tile = np.asarray(Image.open("code/tt_hoptimus/samples/cmu1_t0.png").convert("RGB"))   # 224 x 224 at 0.5 mpp, CC0
with open_p150() as device:
    model = HOptimus(backend="tt", profile="accurate", weights="hoptimus0", device=device)
    cls = model.embed_tiles([tile])                  # (1, 1536) fp32
    tiles, emb = model.embed_slide("slide.svs")      # host tiling at 0.5 mpp, (n_tiles, 1536)
```

`examples/quickstart.py` runs this on the shipped sample and writes `examples/output/quickstart.json`; `--backend cpu` runs the fp32 reference on any machine.

## `HOptimus(backend="tt", profile="fast", weights=..., device=None)`

| argument | meaning |
|---|---|
| `backend` | `tt` (the TTNN encoder on the open `device`) or `cpu` (fp32 timm reference) |
| `profile` | `fast` (bfloat8_b block matmul weights except fc2, HiFi3 matmuls) or `accurate` (bf16, HiFi4); both run attention and LayerNorm at HiFi4 with fp32 accumulation |
| `weights` | `hoptimus0` (default from `HOPTIMUS_WEIGHTS_SOURCE`, gated, from the Hub at the pinned revision or `HOPTIMUS_WEIGHTS`) or `standin` (`$HOPTIMUS_DATA/weights/standin-224.safetensors`) |
| `device` | an open device (`tt_hoptimus.tt.device.open_p150()`); the caller owns opening and closing it |

| method | input | output |
|---|---|---|
| `embed(pixels)` | `(N, 3, 224, 224)` normalised fp32 | `(N, 1536)` fp32 CLS after the final LayerNorm |
| `embed_tiles(tiles)` | list of `(224, 224, 3)` uint8 RGB at 0.5 mpp | `(N, 1536)` |
| `embed_slide(path, batch_size=32, min_tissue=0.5)` | a WSI that tiffslide opens | `(tiles, (n, 1536))`, Otsu tissue mask, 0.5 mpp grid |

A non-finite embedding raises `FloatingPointError`. Pixels of another size raise `ValueError`.

## Throughput

`tt_hoptimus.tt.trace.TracedEncoder(model._tt)` captures the encoder for one batch size as a metal trace (fast dispatch, `open_p150(trace_region_size=64 << 20)`); `run_cols(im2col(pixels))` replays it and returns the CLS rows. On a p150 its output equals the eager call bit for bit. `code/scripts/bench.py` measures tiles/s per batch size.

Research use only. Not a medical device.
