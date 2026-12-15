"""Switch the lane to the real H-optimus-0 weights in one command, once bioptimus/H-optimus-0 access is granted:
fetch the checkpoint at the pinned revision, check its MLP against the arch table, re-export the device weights,
regenerate the per-stage goldens, run the host emulation check, then the per-stage sim checks.

  python code/scripts/use_real_weights.py                            # hoptimus0, everything (sim part about 2 sim-h)
  python code/scripts/use_real_weights.py --weights standin --no-sim # the same path on the stand-in, host only
  python code/scripts/use_real_weights.py --dry-run                  # print the steps

It ends with one verdict per sim case (each chained run must PASS, each profile's perturbed negative control must miss
its gates; a chained miss is XFAIL only for a profile whose gates are unfrozen) plus the committed-evidence suite, and
exits non-zero when any of them does not hold.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLIDE = Path(os.environ.get("HOPTIMUS_DATA", ROOT / "data")) / "wsi" / "CMU-1.svs"
SAMPLE = "cmu1_t0"
ACCESS = "The owner must request access at https://huggingface.co/bioptimus/H-optimus-0"
SIM_CASES = [("accurate", "chained"), ("fast", "chained"), ("accurate", "perturbed"), ("fast", "perturbed")]


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]


def steps(weights: str, sim: bool) -> list[Step]:
    py = (sys.executable,)
    out = [Step("fetch", py + (__file__, "--weights", weights, "--only", "fetch"))] if weights == "hoptimus0" else []
    out += [Step("export", py + ("code/scripts/export_weights.py", weights)),
            Step("goldens", py + ("code/scripts/make_goldens.py", str(SLIDE), "--weights", weights)),
            Step("host_check", py + (__file__, "--weights", weights, "--only", "host_check"))]
    if sim:
        out += [Step(f"sim_{p}_{m}", ("./sim.sh", "python", "code/scripts/stage_pcc.py", "--profile", p, "--sample", SAMPLE,
                                      "--mode", m, "--weights", weights)) for p, m in SIM_CASES]
    return out


def fetch() -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    from tt_hoptimus.reference.arch import HOPTIMUS0
    from tt_hoptimus.reference.hoptimus import HOPTIMUS0_REPO, HOPTIMUS0_REVISION, WEIGHT_FILES

    target = Path(WEIGHT_FILES["hoptimus0"])
    if target.name != "pytorch_model.bin":
        raise SystemExit(f"HOPTIMUS_WEIGHTS={target} must end in pytorch_model.bin: the fetch writes the hub file name "
                         f"into {target.parent}")
    try:
        got = {f: hf_hub_download(HOPTIMUS0_REPO, f, revision=HOPTIMUS0_REVISION, local_dir=target.parent)
               for f in ("config.json", "pytorch_model.bin")}
    except GatedRepoError:
        raise SystemExit(f"{HOPTIMUS0_REPO} is gated for this token. {ACCESS}")
    import torch

    fc1 = torch.load(got["pytorch_model.bin"], map_location="cpu", weights_only=True)["blocks.0.mlp.fc1.weight"]
    mlp = "swiglu" if fc1.shape[0] == 2 * HOPTIMUS0.mlp_hidden else "gelu" if fc1.shape[0] == HOPTIMUS0.mlp_hidden else None
    if mlp != HOPTIMUS0.mlp:
        raise SystemExit(f"checkpoint fc1 {tuple(fc1.shape)} does not fit arch mlp={HOPTIMUS0.mlp!r} "
                         f"(mlp_hidden {HOPTIMUS0.mlp_hidden}); set `mlp` / `mlp_hidden` in reference/arch.py")
    print(json.dumps({"fetched": got["pytorch_model.bin"], "revision": HOPTIMUS0_REVISION, "mlp": mlp}))


def host_check(weights: str) -> None:
    import torch

    from tt_hoptimus import goldens
    from tt_hoptimus.reference.hoptimus import DATA
    from tt_hoptimus.stage_check import host_emulation
    from tt_hoptimus.tt.weights import LazyState

    torch.set_num_threads(4)
    r = host_emulation(LazyState(str(DATA / "weights" / f"{weights}-224.safetensors")), goldens.load(SAMPLE, weights))
    worst = min(r["stages"], key=lambda k: r["stages"][k]["pcc"])
    print(json.dumps({"host_check": weights, "sample": SAMPLE, "stages": len(r["stages"]),
                      "min_pcc": r["stages"][worst]["pcc"], "min_stage": worst, "failures": r["failures"]}))
    if r["failures"]:
        raise SystemExit(1)


def verdicts(weights: str) -> list[tuple[str, str]]:
    """(profile.mode, PASS | XFAIL | FAIL | MISSING) for each sim case, from the result files the sim steps wrote."""
    from tt_hoptimus.stage_check import GATES, RESULTS, result_path, verdict

    g = json.loads(GATES.read_text())
    out = []
    for p, m in SIM_CASES:
        f = result_path(p, SAMPLE, m, weights, RESULTS)
        out.append((f"{p}.{m}", verdict(json.loads(f.read_text()), g) if f.exists() else "MISSING"))
    return out


def render_sim_results(env: dict) -> None:
    with open(ROOT / "SIM_RESULTS.md", "w") as out:
        subprocess.run((sys.executable, "code/scripts/sim_results.py"), cwd=ROOT, env=env, stdout=out, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="hoptimus0", choices=["hoptimus0", "standin"])
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["fetch", "host_check"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.only == "fetch":
        return fetch()
    if a.only == "host_check":
        return host_check(a.weights)
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'code'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    from tt_hoptimus.stage_check import GATE_EXIT

    for s in steps(a.weights, not a.no_sim):
        print(f"== {s.name}: {' '.join(s.argv)}", flush=True)
        if a.dry_run:
            continue
        rc = subprocess.run(s.argv, cwd=ROOT, env=env).returncode
        if rc and not (s.name.startswith("sim_") and rc == GATE_EXIT):
            raise SystemExit(f"step {s.name} failed")
    if a.dry_run or a.no_sim:
        return
    render_sim_results(env)
    v = verdicts(a.weights)
    for case, status in v:
        print(f"{status} {case}")
    evidence = subprocess.run((sys.executable, "-m", "pytest", "-q", "code/tt_hoptimus/tests/test_gates_evidence.py"),
                              cwd=ROOT, env=env).returncode
    print(f"{'PASS' if evidence == 0 else 'FAIL'} test_gates_evidence.py")
    if evidence or any(status not in ("PASS", "XFAIL") for _, status in v):
        raise SystemExit(f"{a.weights}: a sim case or the evidence suite did not hold; SIM_RESULTS.md shows the numbers")


if __name__ == "__main__":
    main()
