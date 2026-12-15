**Research use only. Not a medical device. Not for diagnosis or treatment.**

# H-optimus-0 on Tenstorrent p150a

Bioptimus' H-optimus-0 pathology tile encoder running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend, a whole-slide tiling pipeline and an HTTP server.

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

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a (stand-in weights)**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/h-optimus-0-p150
cd h-optimus-0-p150
pip install -e ".[server]"
```

**Run.**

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

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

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

- **Weights are not in this repository and are never redistributed.** The code downloads
  [bioptimus/H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) at commit
  `b145cc1e6c6b30d3251aa8b1f844e6974188a743` from Hugging Face when you select it. Every device number in this
  repository uses the stand-in weights `timm/vit_giant_patch14_reg4_dinov2.lvd142m` (Apache-2.0, same
  architecture), also downloaded at run time.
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
  hf download bioptimus/H-optimus-0 --revision b145cc1e6c6b30d3251aa8b1f844e6974188a743
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The three sample tiles are cut from the openslide-testdata slide CMU-1.svs, CC0-1.0. The NCT-CRC-HE
  evaluation tiles (CC BY 4.0) are not redistributed. See [NOTICE](NOTICE) and
  `code/tt_hoptimus/samples/README.md`.
