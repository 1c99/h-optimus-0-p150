"""Minimal FastAPI server: POST /predict with one base64 224 x 224 RGB tile (PNG or JPEG at 0.5 mpp) -> CLS embedding.

Env: HOPTIMUS_BACKEND (tt | cpu, default tt), HOPTIMUS_PROFILE (fast | accurate), TT_MESH_SHAPE (1x1 only).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import os
import re
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from tt_hoptimus.reference.arch import HOPTIMUS0

MAX_BYTES = 4 << 20
STATE: dict = {}
LOCK = threading.Lock()


def parse_mesh_shape(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2:
        raise ValueError(f"mesh shape {text!r}: expected two integers")
    return nums[0], nums[1]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str


def decode_tile(b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"image is not valid base64: {e}") from e
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"image over {MAX_BYTES} bytes")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("PNG", "JPEG"):
            raise HTTPException(400, f"image format {im.format}: expected PNG or JPEG")
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"image cannot be decoded: {e}") from e
    if im.size != (HOPTIMUS0.img, HOPTIMUS0.img):
        raise HTTPException(400, f"tile is {im.size[0]} x {im.size[1]}; expected 224 x 224 at 0.5 mpp")
    return np.asarray(im, dtype=np.uint8)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        from tt_hoptimus.api import HOptimus

        backend = os.environ.get("HOPTIMUS_BACKEND", "tt")
        profile = os.environ.get("HOPTIMUS_PROFILE", HOptimus.DEFAULT_PROFILE)
        parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        with contextlib.ExitStack() as stack:
            device = None
            if backend == "tt":
                from tt_hoptimus.tt.device import open_p150

                device = stack.enter_context(open_p150())
            STATE["model"] = HOptimus(backend=backend, profile=profile, device=device)
            yield
            STATE.clear()
            return
    yield


app = FastAPI(title="h-optimus-0-p150", lifespan=lifespan)


@app.get("/health")
def health():
    if "model" not in STATE:
        raise HTTPException(503, "starting")
    return {"status": "ok"}


@app.get("/info")
def info():
    m = STATE.get("model")
    return {"model": "h-optimus-0-p150", "backend": getattr(m, "backend", None), "profile": getattr(m, "profile", None),
            "weights": getattr(m, "weights", None), "revision": getattr(m, "DEFAULT_REVISION", None)}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    tile = decode_tile(req.image)
    m = STATE.get("model")
    if m is None:
        raise HTTPException(503, "starting")
    t1 = time.perf_counter()
    with LOCK:
        t2 = time.perf_counter()
        try:
            cls = m.embed_tiles([tile])[0]
        except FloatingPointError as e:
            raise HTTPException(500, str(e)) from e
    t3 = time.perf_counter()
    return {"model": "h-optimus-0-p150", "backend": m.backend, "profile": m.profile, "cls": cls.tolist(),
            "cls_norm": float(cls.norm()),
            "timing_ms": {"decode": round(1e3 * (t1 - t0), 2), "lock_wait": round(1e3 * (t2 - t1), 2),
                          "model_call": round(1e3 * (t3 - t2), 2), "total": round(1e3 * (time.perf_counter() - t0), 2)}}
