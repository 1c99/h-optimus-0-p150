# H-optimus-0 on Tenstorrent p150a: accuracy

**Stand-in weights: these results use the timm weights of the same architecture (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`), because the H-optimus-0 weights are gated. They say nothing about the accuracy of the real H-optimus-0 weights on the p150a.**

Port verdict: **FAIL**. `accurate`: 4 PASS, 2 FAIL, 3 NOT-GATED; `fast`: 3 PASS, 3 FAIL, 3 NOT-GATED.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `39defa3`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `cls_cosine`, `patch_cosine_mean`; out_of_envelope: `batch_vs_single_cls_cosine`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `39defa3`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

`fast` uses bfloat8_b (bfp8) block weights, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

`accurate` also misses rows. It uses bf16 weights, so bfp8 does not explain these misses; the cause is not established.

The Python class defaults to `fast`, which misses 3 rows of the bf16 envelope. `accurate` misses 2 rows. The card's default profile is `accurate`.

## `accurate` profile

4 PASS, 2 FAIL, 3 NOT-GATED.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.999963 | 3.73e-05 | 1.958e-05 | 3.937e-05 | PASS |  |
| sample | patch_cosine_mean | 0.999604 | 0.0003958 | 0.0002482 | 0.0003822 | FAIL | outside the bf16 envelope |
| sample | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| gate | cls_cosine | 0.999815 | 0.0001848 | 0.000139 | 0.0002184 | PASS |  |
| gate | patch_cosine_mean | 0.996995 | 0.003005 | 0.004179 | 0.006278 | PASS |  |
| gate | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| heldout | cls_cosine | 0.999621 | 0.0003795 | 0.000146 | 0.0002289 | FAIL | outside the bf16 envelope |
| heldout | patch_cosine_mean | 0.997238 | 0.002762 | 0.003562 | 0.005353 | PASS |  |
| heldout | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |

## `fast` profile

3 PASS, 3 FAIL, 3 NOT-GATED.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.999951 | 4.898e-05 | 1.958e-05 | 3.937e-05 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row |
| sample | patch_cosine_mean | 0.999551 | 0.0004485 | 0.0002482 | 0.0003822 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| sample | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| gate | cls_cosine | 0.999812 | 0.0001884 | 0.000139 | 0.0002184 | PASS |  |
| gate | patch_cosine_mean | 0.996838 | 0.003162 | 0.004179 | 0.006278 | PASS |  |
| gate | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |
| heldout | cls_cosine | 0.999591 | 0.0004095 | 0.000146 | 0.0002289 | FAIL | outside the bf16 envelope; `accurate` misses this row too |
| heldout | patch_cosine_mean | 0.997277 | 0.002723 | 0.003562 | 0.005353 | PASS |  |
| heldout | batch_vs_single_cls_cosine | 1 (batch vs single) | n/a | n/a | n/a | NOT-GATED | see note 1 |

## Notes

1. NOT-GATED: These rows compare the p150a's batch run with its single-tile run, not with fp32, so they are reported but not judged. Recorded reason: not a comparison with ref_fp32 (`eval/gates_v2.metrics.json`: compares the device's batched CLS embedding with the device's per-tile CLS embedding (batch against single run), not an output with ref_fp32; reported, not a v2 gate).

## Code after the run

This run used the code at commit `39defa3`. The code changed after the run. On the same card, every device output of both profiles (126 outputs per profile) is bit-identical before (`38b5139`) and after (`dd805a2`) the change, so the result still holds ([`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)
- [`eval/gates_v2.metrics.json`](../eval/gates_v2.metrics.json)
- [`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed with the `eval` extra in the tt-metal Python environment, a p150a, the stand-in
weights in `data/weights/dinov2-g14-reg4/` ([SERVING.md, "Any machine, `cpu` backend"](../SERVING.md#11-any-machine-cpu-backend)), their 224 px export for the device
(`python code/scripts/export_weights.py standin`) and the NCT-CRC-HE shards (`code/scripts/fetch_samples.sh`). The three
commands below rewrite the committed `eval/v2/reference_manifest.v2.json` and `cleanroom-v2/results.json`: run them in a
separate clone, so the recorded result stays as it is. `refs` also needs a committed (clean) tree and stops unless the CPU environment matches
the pre-registered one. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
