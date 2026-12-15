"""Per-stage gates on the simulator for one (profile, sample, mode); see tt_hoptimus/stage_check.py.

  ./sim.sh python code/scripts/stage_pcc.py --profile fast --sample cmu1_t0 --mode chained

Exit code 3 (stage_check.GATE_EXIT) when a chained run misses a gate or the perturbed negative control meets them all.
"""

import argparse
import json
import sys

import torch

from tt_hoptimus.reference.hoptimus import DATA
from tt_hoptimus.stage_check import exit_code, run_case, run_poison
from tt_hoptimus.tt.device import open_p150
from tt_hoptimus.tt.weights import LazyState

ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
ap.add_argument("--sample", default="cmu1_t0")
ap.add_argument("--mode", default="chained", choices=["chained", "isolated", "perturbed", "poison"])
ap.add_argument("--weights", default="standin")
args = ap.parse_args()
torch.set_num_threads(4)
sd = LazyState(str(DATA / "weights" / f"{args.weights}-224.safetensors"))
with open_p150() as dev:
    if args.mode == "poison":
        r = run_poison(dev, sd, args.profile, args.sample, args.weights)
        print("RESULT", json.dumps(r))
    else:
        r = run_case(dev, sd, args.profile, args.sample, args.mode, args.weights)
        print("RESULT", json.dumps({k: r[k] for k in ("profile", "sample", "mode", "task", "sim_wall_s", "gate_failures")}))
sys.exit(0 if args.mode == "poison" else exit_code(args.mode, r["gate_failures"]))
