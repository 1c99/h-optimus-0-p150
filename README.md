**Research use only. Not a medical device. Not for diagnosis or treatment.**

**Every device number here uses stand-in weights (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`, same architecture). The real H-optimus-0 weights have not run on the p150a.**

# H-optimus-0 on Tenstorrent p150a

The architecture of Bioptimus' H-optimus-0 pathology tile encoder (ViT-g/14) on one Tenstorrent Blackhole p150a, tested with stand-in weights, with an fp32 CPU reference backend, a whole-slide tiling pipeline and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/h-optimus-0-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/h-optimus-0-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a (stand-in weights)](https://img.shields.io/badge/status-Runs%20on%20p150a%20%28stand--in%20weights%29-green)](#results-on-tenstorrent-p150a)

## What it does

- Embeds one 224 x 224 H&E tile at 0.5 microns per pixel into the 1536-value CLS embedding of H-optimus-0, a ViT-g/14 with 4 register tokens.
- Tiles a whole slide on the host (tiffslide, Otsu tissue mask, 0.5 mpp grid) and embeds every tissue tile (`embed_slide`).
- Runs the TTNN port on the p150a (`tt`) or the fp32 timm reference on any CPU (`cpu`), in two precision profiles: `fast` (bfloat8_b block weights except fc2, HiFi3) and `accurate` (bf16, HiFi4, the card default).
- Serves `POST /predict` (one tile per request), `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Encoder, device trace replay, batch 1 (p50, N=50) | 19.1 | 21.6 | ms |
| Encoder, device trace replay, batch 64 (p50, N=50) | 584.2 | 712.1 | ms |
| Encoder throughput, device trace replay, batch 64 (batch / p50) | 109.5 | 89.9 | tiles/s |
| Python `HOptimus.embed_tiles`, eager, batch 1 (p50, N=50) | 19.8 | 22.6 | ms |
| Served `POST /predict`, client wall (p50, N=50) | 22.8 | 25.3 | ms |

Source: [`speed_table.accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.accurate.json), [`speed_table.fast.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/h-optimus-0-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a (stand-in weights)** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/h-optimus-0-p150
cd h-optimus-0-p150
pip install -e ".[server]"
```

**Run.** The `cpu` snippet below reads the gated weights from `data/weights/h-optimus-0/pytorch_model.bin`, so get access
and download the file first ([Model licence and weights](#model-licence-and-weights)).

```python
import numpy as np
from PIL import Image
from tt_hoptimus.api import HOptimus

tile = np.asarray(Image.open("code/tt_hoptimus/samples/cmu1_t0.png").convert("RGB"))
model = HOptimus(backend="cpu", profile="accurate", weights="hoptimus0")   # gated: request access first
print(model.embed_tiles([tile]).shape)                                     # (1, 1536)
```

**Serve.**

```bash
HOPTIMUS_BACKEND=tt python -m uvicorn --port 20000 --lifespan on tt_hoptimus.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

**Stand-in weights: these results use the timm weights of the same architecture (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`), because the H-optimus-0 weights are gated. They say nothing about the accuracy of the real H-optimus-0 weights on the p150a.**

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 9 | 4 | 2 | 0 | 3 | 0 |
| `fast` | 9 | 3 | 3 | 0 | 3 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-15 on the test PC's p150a, code at `39defa3`.

Rows that did not pass:

- `accurate`, sample, patch_cosine_mean: device vs fp32 0.999604, d_device 0.0003958 > bound 0.0003822 (e_ref 0.0002482): **FAIL**, outside the bf16 envelope.
- `accurate`, heldout, cls_cosine: device vs fp32 0.999621, d_device 0.0003795 > bound 0.0002289 (e_ref 0.000146): **FAIL**, outside the bf16 envelope.
- `fast`, sample, cls_cosine: device vs fp32 0.999951, d_device 4.898e-05 > bound 3.937e-05 (e_ref 1.958e-05): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row.
- `fast`, sample, patch_cosine_mean: device vs fp32 0.999551, d_device 0.0004485 > bound 0.0003822 (e_ref 0.0002482): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- `fast`, heldout, cls_cosine: device vs fp32 0.999591, d_device 0.0004095 > bound 0.0002289 (e_ref 0.000146): **FAIL**, outside the bf16 envelope; `accurate` misses this row too.
- 3 `accurate` and 3 `fast` rows: **NOT-GATED**. These rows compare the p150a's batch run with its single-tile run, not with fp32, so they are reported but not judged. Recorded reason: not a comparison with ref_fp32 (`eval/gates_v2.metrics.json`: compares the device's batched CLS embedding with the device's per-tile CLS embedding (batch against single run), not an output with ref_fp32; reported, not a v2 gate). Measured value: batch_vs_single_cls_cosine 1.

`fast` uses bfloat8_b (bfp8) block weights, which are less precise than bf16 by design, so its rows can fall outside the bf16 envelope. Its agreement with fp32 is the `device vs fp32` value.

`accurate` also misses rows. It uses bf16 weights, so bfp8 does not explain these misses; the cause is not established.

The Python class defaults to `fast`, which misses 3 rows of the bf16 envelope. `accurate` misses 2 rows. The card's default profile is `accurate`.

This run used the code at commit `39defa3`. The code changed after the run. On the same card, every device output of both profiles (126 outputs per profile) is bit-identical before (`38b5139`) and after (`dd805a2`) the change, so the result still holds ([`bitcheck/`](packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)).

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `39defa3`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Every device number uses stand-in weights of the same architecture (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`), because the H-optimus-0 weights are gated. The real weights have not run on the device. Speed should not depend on the weight values.
- Research use only. Embeddings are features for research probes and aggregators, not a diagnosis.
- Input is one 224 x 224 RGB tile at 0.5 microns per pixel. Tiles of another size raise `ValueError`.
- `POST /predict` takes one tile per request. Batches run through the Python API (`embed_tiles`, `embed_slide`).
- The Python class and a bare server run default to `fast`, while the card's default profile is `accurate`. Pass `profile=` or set `HOPTIMUS_PROFILE`.
- No task evaluation ran on the device. A probe on stand-in embeddings says nothing about H-optimus-0.

## Citation

Cite H-optimus-0 as Bioptimus gives it: C. Saillard, R. Jenatton, F. Llinares-López et al.,
[H-optimus-0](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0) (software, 2024).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code uses
  [bioptimus/H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) at commit
  `b145cc1e6c6b30d3251aa8b1f844e6974188a743`. The `tt` backend downloads it from Hugging Face if it finds no local
  copy; the `cpu` backend only reads a local file (`data/weights/h-optimus-0/pytorch_model.bin`, or the path in
  `HOPTIMUS_WEIGHTS`). Every device number in this repository uses the stand-in weights
  `timm/vit_giant_patch14_reg4_dinov2.lvd142m` (Apache-2.0, same architecture), which you download yourself
  ([SERVING.md](SERVING.md)).
- **Upstream terms.** H-optimus-0 is released by Bioptimus under Apache-2.0 and is gated: you must request access
  on the [model page](https://huggingface.co/bioptimus/H-optimus-0) and accept its access conditions, which state
  that the model is provided as-is, has not been reviewed or approved by any regulatory body, and that users are
  responsible for regulatory and data-protection compliance. [NOTICE](NOTICE) quotes them in full. Your use of the
  weights is governed by those terms.
- **Download.** After your access request is approved, log in with your own account and download the pinned
  commit:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token, from the account that was granted access
  # from the repository root (data/ is git-ignored)
  hf download bioptimus/H-optimus-0 pytorch_model.bin --revision b145cc1e6c6b30d3251aa8b1f844e6974188a743 \
    --local-dir data/weights/h-optimus-0
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The three sample tiles are cut from the openslide-testdata slide CMU-1.svs, CC0-1.0. The NCT-CRC-HE
  evaluation tiles (CC BY 4.0) are not redistributed. See [NOTICE](NOTICE) and
  `code/tt_hoptimus/samples/README.md`.
