"""The tile encoder as one metal trace on command queue 0, for one batch size (`tt_med_common.trace.TracedEncoder`):
im2col columns in a persistent device buffer, `TtHOptimus.encode_cols` captured once, the CLS rows of the final
LayerNorm as the output buffer.

    enc = TracedEncoder(model)            # device opened with open_p150(trace_region_size=...)
    model.encode(pixels)                  # compile the programs once, eagerly, before the capture
    enc.capture(im2col(pixels))           # fixes the batch size
    cls = enc.run_cols(im2col(pixels2))   # H2D into the input buffer, execute_trace, read (B, 1536)
    enc.close()
"""

from __future__ import annotations

from tt_hoptimus._vendor.tt_med_common import trace as _trace

DEFAULT_TRACE_REGION_SIZE = 64 << 20  # a guess for 40 blocks x ~20 ops; end_trace_capture says if it is short


class TracedEncoder(_trace.TracedEncoder):
    def __init__(self, model, ttnn_mod=None):
        super().__init__(model, ttnn_mod, select_row=0)
