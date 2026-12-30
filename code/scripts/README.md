# code/scripts

Release v0.2 does not ship the v1 gates, reference outputs or goldens. Without them `make_sample_refs.py` stops on the
missing `tests/goldens/manifest.json`. `speed_table.py` prints the rows and then exits 1, because the public
`tt-model.yaml` has no speed-table block.

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the NCT-CRC-HE CRC-VAL-HE-7K parquet shards (CC BY 4.0, sha256-checked) that the e2e gate and held-out cases read | no |
| `make_e2e_subsets.py` | pins the e2e gate and held-out tiles by shard, row and sha256 (`tests/e2e_subsets.json`) | no |
| `make_sample_refs.py` | writes `samples/<name>.reference.json`, the fp32 CPU CLS of each shipped tile | no |
| `bench.py` | tiles/s per batch on one p150: trace replay, traced call from host pixels, eager Python call, served `/predict`; p50 / p90 / N, JSON with `--out` | yes |
| `speed_table.py` | writes the card's throughput rows from `packaging/evidence/p150/wavefive-r7-9700x/speed_table.<profile>.json` | no |
| `profile_summary.py` | op tables from a device-profiler ops CSV | no |
| `make_demo.py` | renders the sample tiles and their CLS similarity to `media/`, writes `media/ATTRIBUTION.md` | `--backend tt`: yes |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py --expect-backend tt` against it, always stops the container it served with `tt-model stop`, refuses to start over an existing container of the same name | yes |
| `export_weights.py` | writes the 224 px state dict the device loads (stand-in or H-optimus-0) as safetensors | no |
| `make_goldens.py` | per-stage fp32 goldens of the sample tiles that `tests/test_pcc_device.py` compares against | no |
| `stage_pcc.py` | per-stage PCC of one (profile, sample, mode) case on a device | yes |
| `freeze_gates.py` | freezes one profile's per-stage gates at its first green run; never changes a threshold | no |
| `tile_slide.py` | runs the host slide pipeline on one WSI | no |
| `use_real_weights.py` | the steps to rerun once the gated weights are available | yes |

`source.extra_code` ships `bench.py`, `container_smoke.sh` and `export_weights.py` beside `tt_hoptimus`, because
`SERVING.md`, `PYTHON.md` and the `tt_hoptimus.api` error for unexported stand-in weights name them; the other
scripts stay in the repository.
