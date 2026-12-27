# Changelog

All notable changes to h-optimus-0-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section
  4(d)).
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
