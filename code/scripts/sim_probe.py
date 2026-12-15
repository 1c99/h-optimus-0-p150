"""Sim cost probe: N blocks of the stand-in weights at the real token shape, device vs the fp32 emulation of the
same folded block, with wall times. Labels every time as ttsim slow-dispatch wall time, not device latency.

  ./sim.sh python code/scripts/sim_probe.py --profile fast --blocks 1 --batch 1
"""

import argparse
import json
import time

import torch

from tt_hoptimus.reference.arch import HOPTIMUS0 as A
from tt_hoptimus.reference.hoptimus import DATA
from tt_hoptimus.tt.weights import LazyState, block_tensors, host_block

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="fast")
ap.add_argument("--blocks", type=int, default=1)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--batch", type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(4)

import ttnn  # noqa: E402, F401

from tt_hoptimus.tt.device import open_p150  # noqa: E402
from tt_hoptimus.tt.model import TtHOptimus, to_host  # noqa: E402
from tt_hoptimus.tt.profiles import PROFILES  # noqa: E402

sd = LazyState(str(DATA / "weights" / "standin-224.safetensors"))
x0 = torch.randn(args.batch, A.tokens, A.dim, generator=torch.Generator().manual_seed(0))
x0 = x0.bfloat16().float()
ref = x0
for i in range(args.start, args.start + args.blocks):
    ref = host_block(block_tensors(sd, i), ref)
out = {"profile": args.profile, "blocks": [args.start, args.start + args.blocks], "batch": args.batch}
with open_p150() as dev:
    t = time.perf_counter()
    m = TtHOptimus(dev, sd, PROFILES[args.profile], start=args.start, stop=args.start + args.blocks, with_ends=False)
    out["upload_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    y, _ = m.run(m.upload_tokens(x0))
    got = to_host(y)
    out["forward_s"] = round(time.perf_counter() - t, 1)
g, a = ref.double().flatten(), got.double().flatten()
out["pcc"] = float(torch.corrcoef(torch.stack([g, a]))[0, 1])
out["nrmse"] = float((a - g).pow(2).mean().sqrt() / g.std())
out["note"] = "ttsim slow-dispatch wall seconds, not device latency; input random bf16 tokens, stand-in weights"
print("RESULT", json.dumps(out), flush=True)
