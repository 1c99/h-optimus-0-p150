# Changelog

All notable changes to h-optimus-0-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-15

### Added

- First public release of H-optimus-0 on Tenstorrent p150a.
- TTNN port of H-optimus-0 (`bioptimus/H-optimus-0`, gated) for one Tenstorrent p150a, with `fast` and `accurate` profiles and a metal trace of the encoder.
- fp32 CPU reference backend (`cpu`), a host whole-slide tiling pipeline (`embed_slide`) and `code/scripts/use_real_weights.py` to switch from the stand-in weights to the real ones.
- FastAPI server (`POST /predict`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the WAVEFIVE test PC, 2026-12-10, measured with stand-in weights of the same architecture, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
