# Serving H-optimus-0 (bioptimus/H-optimus-0) on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the authoring source of the tt-model container package `1c99/h-optimus-0-p150` (`kind: tt-dit-server`, schema 5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_hoptimus/server/app.py` the ASGI app uvicorn runs. Weights are a pinned pointer, never baked into the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unmodified |
| weights | `bioptimus/H-optimus-0` @ `b145cc1e6c6b30d3251aa8b1f844e6974188a743`, file `pytorch_model.bin` (1.13B parameters), gated: the owner must accept the terms on the Hub before serve can download it |
| app | `tt_hoptimus.server.app:app` (uvicorn; the ASGI lifespan loads the weights, opens the device and uploads them) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768)`; `TT_DISPATCH_CORE_TYPE` `auto` (the default on a card: worker dispatch and an 11 x 10 grid, with a warning, because the pinned tt-metal has no Blackhole ETH-dispatch patch), `worker` or `eth` (`code/tt_hoptimus/tt/device.py`) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| backends | `HOPTIMUS_BACKEND=tt` (pinned in the manifest) or `cpu` (the fp32 timm reference, for hosts without a device) |
| weights source | `HOPTIMUS_WEIGHTS_SOURCE=hoptimus0` (pinned) or `standin` (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`, exported with `code/scripts/export_weights.py standin`) |

## 1. Run on the host (no Docker)

### 1.1 Any machine, `cpu` backend

```bash
pip install -e ".[server,test]"
# the stand-in weights, about 4.5 GB, once (data/ is git-ignored)
hf download timm/vit_giant_patch14_reg4_dinov2.lvd142m model.safetensors \
  --revision 6994d74074a8f74e220de3f403dc49dd5d8ae704 --local-dir data/weights/dinov2-g14-reg4
HOPTIMUS_BACKEND=cpu HOPTIMUS_WEIGHTS_SOURCE=standin \
  python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_hoptimus.server.app:app &
S=$!
python code/tt_hoptimus/server/smoke_test.py --url http://127.0.0.1:20102 --wait 600 --expect-backend cpu
R=$?; kill -TERM $S; wait $S; echo exit=$R
```

**In this release the smoke test does not pass, on any backend.** `samples/cmu1_t0.reference.json` is not shipped, so
after `/predict` answers 200 `smoke_test.py` stops with `FileNotFoundError` on that file and does not run its two
bad-request checks; the block above then prints `exit=1`. The same applies to the smoke test in 1.2 and in `container_smoke.sh` (section 2).
To send one request by hand, use the `curl` lines of the quickstart in `tt-model.yaml` against your port.

### 1.2 One p150

```bash
pip install -e ".[server,test,eval]"       # into a tt-metal python_env at the pin
export HOPTIMUS_DATA=<data dir>            # set it first: the scripts below read and write there
# It must hold weights/standin-224.safetensors and nct/data. To make them: download the stand-in as in 1.1 with
# --local-dir $HOPTIMUS_DATA/weights/dinov2-g14-reg4, then run
#   python code/scripts/export_weights.py standin && bash code/scripts/fetch_samples.sh
python -m pytest -q -m device code/tt_hoptimus/tests
HOPTIMUS_BACKEND=tt HOPTIMUS_PROFILE=accurate HOPTIMUS_WEIGHTS_SOURCE=standin \
  python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_hoptimus.server.app:app &
python code/tt_hoptimus/server/smoke_test.py --url http://127.0.0.1:20102 --wait 1800 --expect-backend tt --profile accurate
python code/scripts/bench.py --profile fast --batches 1 4 8 16 32 64 --out speed_table.fast.json
```

Fast dispatch is required for the trace rows of `bench.py` (leave `TT_METAL_SLOW_DISPATCH_MODE` unset). A process that has opened the p150 holds it until it exits, so start a server in its own process, never from one that has opened the device. The card's speed rows and the device-test results come from these commands on a p150a (`packaging/evidence/p150/wavefive-r7-9700x/`).

### 1.3 Batching

`POST /predict` takes one tile. `HOptimus.embed_tiles(tiles)` and `HOptimus.embed_slide(path, batch_size=32)` run a batch of tiles in one device call; attention runs over the whole batch in one call, and on a p150 a batch of 8 gives each tile the same CLS bits it gets alone.

## 2. Package, serve (Docker)

```bash
TTM=<tt-model-manager checkout>
$TTM/.venv/bin/python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"
tt-model package --container tt-model.yaml --out <out>
bash code/scripts/container_smoke.sh <out>/h-optimus-0-p150 20000 --profile accurate
```

The container image has not been built: `build_info.json` records `image: null`.

## 3. Endpoints

| method, path | body | answer |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` once the model is on the device, 503 before |
| `GET /info` | | model, backend, profile, weights source, revision |
| `POST /predict` | `{"image": "<base64 PNG or JPEG, 224 x 224 RGB at 0.5 mpp>"}` | `{"model", "backend", "profile", "cls": [1536], "cls_norm", "timing_ms": {"decode", "lock_wait", "model_call", "total"}}` |

Errors: 400 for a body that is not base64, not PNG or JPEG, or not 224 x 224; 413 over 4 MiB; 500 for a non-finite embedding. Requests run one at a time on the device (a lock).

Research use only. Not a medical device.
