# Performance

Every number below was measured on 2026-12-10 on the platform below with stand-in weights of the same
architecture (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`), because the H-optimus-0 weights are gated. Speed
should not depend on the weight values; it has not been measured on the real weights. Every number is read from
the JSON files in [`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/).

One p150a in the test PC: AMD Ryzen 7 9700X, ASRock B850M, 64 GB DDR5, p150a at PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`, fast dispatch with worker dispatch cores, 11 x 10 compute grid, 1 command queue.

## How the rows are measured

`code/scripts/bench.py` measures every row. Rows are warm: p50 and p90 over N calls after the warm-up calls.
Tiles/s is batch / p50. The tiles are the shipped samples and their flips and rotations. The traced encoder's CLS
embedding equals the eager call's bit for bit at batch 1, 4, 8, 16, 32, 64 and 128 in fast and up to 64 in
accurate.

- `fast`: `speed_table.fast.json`, recorded 2026-12-10T14:37:18Z, 5 warm-up calls, N = 50, worker dispatch, 11x10 grid, 1 command queue, weights `standin`.
- `accurate`: `speed_table.accurate.json`, recorded 2026-12-10T14:41:35Z, 5 warm-up calls, N = 50, worker dispatch, 11x10 grid, 1 command queue, weights `standin`.

| path | mode | batch | fast p50 / p90 ms | fast tiles/s | accurate p50 / p90 ms | accurate tiles/s | N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 1 | 19.1 / 19.2 | 52.3 | 21.6 / 21.7 | 46.2 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 4 | 43.9 / 44.0 | 91.1 | 51.9 / 51.9 | 77.1 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 8 | 83.8 / 84.4 | 95.5 | 100.2 / 101.2 | 79.8 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 16 | 157.0 / 157.9 | 101.9 | 188.9 / 189.9 | 84.7 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 32 | 301.7 / 303.4 | 106.1 | 370.5 / 370.7 | 86.4 | 50 |
| Device trace replay, im2col columns already on the device (`execute_trace` + `synchronize_device`) | trace | 64 | 584.2 / 586.6 | 109.5 | 712.1 / 713.9 | 89.9 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 1 | 19.6 / 19.7 | 51.0 | 22.1 / 22.2 | 45.3 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 4 | 44.9 / 45.1 | 89.1 | 53.0 / 53.6 | 75.4 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 8 | 86.3 / 87.1 | 92.7 | 101.8 / 102.8 | 78.6 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 16 | 160.8 / 162.6 | 99.5 | 192.6 / 193.6 | 83.1 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 32 | 311.0 / 312.5 | 102.9 | 375.6 / 379.6 | 85.2 | 50 |
| Traced call from host pixels: im2col + H2D + trace replay + CLS readback | trace | 64 | 616.2 / 618.0 | 103.9 | 732.0 / 736.3 | 87.4 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 1 | 19.8 / 20.0 | 50.6 | 22.6 / 22.7 | 44.2 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 4 | 43.7 / 45.4 | 91.5 | 52.2 / 54.0 | 76.6 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 8 | 85.7 / 86.0 | 93.4 | 101.6 / 102.0 | 78.8 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 16 | 160.2 / 161.1 | 99.9 | 191.4 / 192.4 | 83.6 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 32 | 314.1 / 315.2 | 101.9 | 374.4 / 376.8 | 85.5 | 50 |
| Python `HOptimus.embed_tiles(tiles)`, eager: normalise + im2col + H2D + encoder + CLS readback | eager | 64 | 615.2 / 618.2 | 104.0 | 733.9 / 738.6 | 87.2 | 50 |
| Served `POST /predict`, HTTP client wall (base64 PNG tile in JSON, CLS out) | served, eager | 1 | 22.8 / 23.3 | 43.8 | 25.3 / 25.7 | 39.6 | 50 |

Batch 128 (fast, 20 calls, [`b128.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/b128.fast.json), recorded
2026-12-10T14:43:49Z) adds little over batch 64: 112.0 against 110.1 tiles/s on the device trace in the same run.

## Reading the table

- Device trace throughput rises from batch 1 to batch 64 in both profiles. The device trace rows are tight (p90
  within 1.0 % of p50), and so are the host-inclusive rows (p90 within 4 % of p50).
- At batch 32 the host side (normalise, im2col, upload, readback) adds 1 to 4 % to the device time.
- Accurate is 22 % slower than fast at batch 64. That fits its HiFi4 bf16 matmuls taking more of the time; this is
  an inference, not profiled in accurate.
- Use the device trace rows and the batch 32 and 64 rows for throughput.

## Graph choices

The block matmuls run on `ttnn.experimental.minimal_matmul`, with fc1 and its gate as one matmul and the SwiGLU
fused in. Attention runs as one SDPA call with a single 288-token chunk. This design was chosen during development
over `ttnn.linear` and over attention in slices of 4 tiles; 64-token SDPA chunks lose accuracy past 4 tiles per
call.

## Precision profiles

| profile | block matmul weights | matmul fidelity | attention and LayerNorm | residual stream |
| --- | --- | --- | --- | --- |
| `fast` | bfloat8_b, except fc2 | HiFi3 | HiFi4, fp32 accumulation | bf16 |
| `accurate` | bf16 | HiFi4 | HiFi4, fp32 accumulation | bf16 |

The Python class and a bare server run default to `fast`; the card's default profile is `accurate`. Pass
`profile=` or set `HOPTIMUS_PROFILE`.
