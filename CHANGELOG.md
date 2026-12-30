# Changelog

All notable changes to h-optimus-0-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-31

### Fixed

- Container package: `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) and checks it in `verify`; `pyproject.toml`
  already required `torch<2.12`. Checked on 2026-12-31: a clean venv with tt-model's server defaults plus the
  manifest's packages (`torch` not pinned) got torch 2.16.0+cpu, and
  `import numpy, torch, PIL, safetensors, huggingface_hub, fastapi, uvicorn,
  pydantic, timm, tiffslide` failed with `AttributeError: module 'torch.jit' has no attribute 'interface'`; with
  `torch==2.11.0` it passed. No container image was built.
- The model card's quickstart downloaded its sample tile from a Hugging Face repository that answers 401. It now uses
  the file of this tag on GitHub.
- README, NOTICE and SERVING.md: the `cpu` backend does not download the H-optimus-0 weights (it reads a local file),
  and no code downloads the stand-in weights. The download commands now put each file where the code reads it.
- SERVING.md and `code/scripts/README.md` say which commands stop on files this release does not ship (the smoke test
  among them).
- `docs/PERFORMANCE.md` cited `b128.fast.json`, which 0.2.0 stopped shipping; the 0.1.0 file is back, unchanged.
- The model card linked Hugging Face packages that are not published; those links now point to GitHub.
- CONTRIBUTING.md and SECURITY.md named a `cpu_fp32` backend (it is `cpu`); LICENSES.md listed `refs/upstream/` files
  that are not in this repository.
- `docs/ACCURACY.md` lists what the reproduce commands need.

### Changed

- `tt_hoptimus.__version__` now exists and equals the release tag.

### Also in this release (on main, not released before)

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.
- The bit-identity record of the code changed after the accuracy run:
  `packaging/evidence/p150/wavefive-r7-9700x/bitcheck/`.

### Changed

- The ViT block, device open and dispatch selection, trace capture and replay, metrics, gate checks with the
  never-loosen rule, server request hardening and bench timing now come from tt-med-common 0.1.0, carried as a pinned
  copy under `code/tt_hoptimus/_vendor/` and checked by `tests/test_vendored_common.py`. Re-run on the test PC's p150a on
  2026-12-15: all 250 device outputs hashed before and after the change are bit-identical
  (`packaging/evidence/p150/wavefive-r7-9700x/tt-med-common-0.1.0/`).
- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- The vendored tt-med-common is now 0.3.0, and the host weight layout comes from its `vit_weights`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of H-optimus-0 on Tenstorrent p150a.
- TTNN port of H-optimus-0 (`bioptimus/H-optimus-0`, gated) for one Tenstorrent p150a, with `fast` and `accurate` profiles and a metal trace of the encoder.
- fp32 CPU reference backend (`cpu`), a host whole-slide tiling pipeline (`embed_slide`) and `code/scripts/use_real_weights.py` to switch from the stand-in weights to the real ones.
- FastAPI server (`POST /predict`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the test PC, 2026-12-10, measured with stand-in weights of the same architecture, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
