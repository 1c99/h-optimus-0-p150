"""Print the card's performance block from eval/sim/<profile>.cmu1_t0.{chained,perturbed}.json (stand-in weights).

  python code/scripts/card_performance.py   (pasted into tt-model.yaml card.performance)
"""

import json

from tt_hoptimus.stage_check import GATED, GATES, RESULTS, failures

G = json.loads(GATES.read_text())
SAMPLE = "cmu1_t0"
PROFILES = ("fast", "accurate")


def load(profile, mode):
    p = RESULTS / f"{profile}.{SAMPLE}.{mode}.json"
    return json.loads(p.read_text()) if p.exists() else None


chained = {p: load(p, "chained") for p in PROFILES}
perturbed = {p: load(p, "perturbed") for p in PROFILES}


def task(profile, key):
    r = chained[profile]
    return "not run" if r is None else f"{r['task'][key]:.6f}"


def stage(profile, name):
    r = chained[profile]
    return "not run" if r is None else f"{r['stages'][name]['pcc']:.6f}"


def worst_block(profile):
    r = chained[profile]
    if r is None:
        return "not run"
    b = {k: v for k, v in r["stages"].items() if k in GATED and k.startswith("block")}
    k = min(b, key=lambda n: b[n]["pcc"])
    return f"{b[k]['pcc']:.6f} ({k})"


gates = G["stage_gates"]["accurate"]
print("All numbers below use stand-in weights (`timm/vit_giant_patch14_reg4_dinov2.lvd142m`, the same architecture),")
print("because the H-optimus-0 weights are gated. Agreement is the device output against the fp32 CPU reference of")
print(f"the same weights on one CC0 tile ({SAMPLE}, cut from CMU-1.svs), all 40 blocks chained on the device.\n")
print("| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |")
print("| --- | --- | --- | --- | --- | --- |")
for label, key in (("CLS cosine to the fp32 reference, stand-in weights", "cls_cosine"),
                   ("Patch-token cosine to the fp32 reference, mean, stand-in weights", "patch_cosine_mean")):
    print(f"| {label} | sample | {task('fast', key)} | {task('accurate', key)} | 1 | 1 |")
print("\n| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |")
print("| --- | --- | --- | --- | --- |")
print(f"| embeddings | {gates['embeddings']['pcc']} | {stage('fast', 'embeddings')} | {stage('accurate', 'embeddings')} | 1 |")
print(f"| worst of 40 blocks | {gates['block']['pcc']} | {worst_block('fast')} | {worst_block('accurate')} | 1 |")
print(f"| final LayerNorm | {gates['final_norm']['pcc']} | {stage('fast', 'final_norm')} | {stage('accurate', 'final_norm')} | 1 |")
print()
for p in PROFILES:
    r = chained[p]
    if r is not None:
        f = failures(r, G)
        print(f"- {p}: {'meets every stage gate' if not f else 'misses ' + '; '.join(f)}.")
for p in PROFILES:
    r = perturbed[p]
    if r is not None:
        f = failures(r, G)
        print(f"- Negative control ({p}, 5 % relative noise on every matmul weight): "
              f"{'fails the gates as it must (' + f[0] + ')' if f else 'PASSES the gates, so they do not detect it'}.")
print("\nSpeed on p150 hardware: not measured. This package has not been run on a p150; every device number above was "
      "measured on the ttsim simulator.")
