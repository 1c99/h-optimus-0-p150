"""AFTER REAL WEIGHTS: deferred. On the stand-in weights a probe says nothing about H-optimus-0, so this is not run
and not a current deliverable.

Tile-level task agreement on NCT-CRC-HE CRC-VAL-HE-7K (Kather et al., Zenodo 1214456, CC-BY-4.0; HF mirror
1aurent/NCT-CRC-HE @ 97765ecb): a linear probe trained on fp32 CPU CLS embeddings, then the device's CLS on N tiles.

  python code/scripts/task_probe.py host                  # fp32 embeddings, probe, the N sim tiles (host, 4 threads)
  ./sim.sh python code/scripts/task_probe.py sim fast      # device CLS of the N sim tiles -> data/task/fast.tt_cls.pt
  python code/scripts/task_probe.py report fast           # eval/task/fast.json: cosine, probe agreement, accuracy
"""

import glob
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tt_hoptimus.reference.hoptimus import DATA, ROOT

torch.set_num_threads(4)
NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TRAIN, TEST, SIM_N, SEED = 40, 24, 16, 0
TASK = DATA / "task"
EVAL = ROOT / "eval" / "task"
WEIGHTS = "standin"


def load_tiles():
    import pyarrow.parquet as pq
    from PIL import Image

    by = {}
    for f in sorted(glob.glob(str(DATA / "nct" / "data" / "CRC_VAL_HE_7K-*.parquet"))):
        t = pq.read_table(f)
        for img, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            by.setdefault(lab, []).append((Path(f).name, img["path"], img["bytes"]))
    rng = np.random.default_rng(SEED)
    split = {"train": [], "test": []}
    for lab in sorted(by):
        idx = rng.permutation(len(by[lab]))[: TRAIN + TEST]
        for j, k in enumerate(idx):
            split["train" if j < TRAIN else "test"].append((lab, *by[lab][k]))
    decode = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))  # noqa: E731
    return split, decode


def host():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from tt_hoptimus.host.preprocess import to_pixels
    from tt_hoptimus.reference.hoptimus import build_model

    split, decode = load_tiles()
    model = build_model(weights=WEIGHTS)
    emb, t0 = {}, time.perf_counter()
    with torch.no_grad():
        for name, rows in split.items():
            out = []
            for i in range(0, len(rows), 16):
                out.append(model(to_pixels([decode(r[3]) for r in rows[i:i + 16]])))
            emb[name] = torch.cat(out).numpy()
    host_s = time.perf_counter() - t0
    y = {k: np.array([r[0] for r in v]) for k, v in split.items()}
    scaler = StandardScaler().fit(emb["train"])
    clf = LogisticRegression(max_iter=5000, C=0.1).fit(scaler.transform(emb["train"]), y["train"])
    acc = float((clf.predict(scaler.transform(emb["test"])) == y["test"]).mean())
    rng = np.random.default_rng(SEED)
    classes = sorted(set(y["test"]))
    picks = []
    while len(picks) < SIM_N:
        for c in classes:
            pool = [i for i in np.flatnonzero(y["test"] == c) if i not in picks]
            if pool and len(picks) < SIM_N:
                picks.append(int(rng.choice(pool)))
    TASK.mkdir(parents=True, exist_ok=True)
    px = to_pixels([decode(split["test"][i][3]) for i in picks])
    torch.save({"pixels": px, "labels": torch.tensor(y["test"][picks]), "fp32_cls": torch.from_numpy(emb["test"][picks]),
                "ids": [split["test"][i][1:3] for i in picks]}, TASK / "sim_tiles.pt")
    np.savez(TASK / "probe.npz", mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_, intercept=clf.intercept_,
             classes=clf.classes_)
    EVAL.mkdir(parents=True, exist_ok=True)
    out = {"weights": WEIGHTS, "classes": [NAMES[c] for c in classes], "train_per_class": TRAIN, "test_per_class": TEST,
           "probe": "StandardScaler + LogisticRegression(C=0.1), fp32 CPU CLS embeddings",
           "fp32_probe_test_accuracy": acc, "test_n": int(len(y["test"])), "sim_tiles": SIM_N,
           "sim_tile_ids": [split["test"][i][1:3] for i in picks], "host_embed_s": round(host_s, 1),
           "note": "stand-in weights (DINOv2 ViT-g/14 reg4) until bioptimus/H-optimus-0 is accepted"}
    (EVAL / "probe.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("classes", "fp32_probe_test_accuracy", "test_n", "host_embed_s")}))


def sim(profile: str, batch: int):
    from tt_hoptimus.tt.device import open_p150
    from tt_hoptimus.tt.model import TtHOptimus, to_host
    from tt_hoptimus.tt.profiles import PROFILES
    from tt_hoptimus.tt.weights import LazyState

    d = torch.load(TASK / "sim_tiles.pt")
    sd = LazyState(str(DATA / "weights" / f"{WEIGHTS}-224.safetensors"))
    cls, t0 = [], time.perf_counter()
    with open_p150() as dev:
        m = TtHOptimus(dev, sd, PROFILES[profile])
        for i in range(0, len(d["pixels"]), batch):
            x, _ = m.run(m.embed(d["pixels"][i:i + batch]))
            y = to_host(m.final_norm(x))
            cls.append(y[:, 0])
            print(f"  batch {i // batch}: {y.shape[0]} tiles, {time.perf_counter() - t0:.0f} s", flush=True)
    torch.save({"tt_cls": torch.cat(cls), "batch": batch, "sim_wall_s": round(time.perf_counter() - t0, 1)},
               TASK / f"{profile}.tt_cls.pt")


def report(profile: str):
    d, t = torch.load(TASK / "sim_tiles.pt"), torch.load(TASK / f"{profile}.tt_cls.pt")
    p = np.load(TASK / "probe.npz")
    predict = lambda e: p["classes"][(((e - p["mean"]) / p["scale"]) @ p["coef"].T + p["intercept"]).argmax(1)]  # noqa: E731
    f32, tt = d["fp32_cls"].double(), t["tt_cls"].double()
    cos = torch.nn.functional.cosine_similarity(f32, tt, dim=-1)
    pf, pt = predict(f32.numpy()), predict(tt.numpy())
    lab = d["labels"].numpy()
    out = {"profile": profile, "weights": WEIGHTS, "n": len(lab), "batch": t["batch"],
           "cls_cosine_min": float(cos.min()), "cls_cosine_mean": float(cos.mean()),
           "probe_agreement": float((pf == pt).mean()), "fp32_probe_accuracy_on_n": float((pf == lab).mean()),
           "tt_probe_accuracy_on_n": float((pt == lab).mean()), "per_tile_cosine": [round(float(c), 6) for c in cos],
           "sim_wall_s": t["sim_wall_s"], "note": "ttsim slow-dispatch wall time, not a speed; stand-in weights"}
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{profile}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_tile_cosine"}))


if __name__ == "__main__":
    {"host": lambda: host(), "sim": lambda: sim(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8),
     "report": lambda: report(sys.argv[2])}[sys.argv[1]]()
