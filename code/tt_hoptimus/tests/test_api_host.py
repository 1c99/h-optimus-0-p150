"""The Python API on the cpu backend with a small reference module: shapes, guards, and the non-finite check."""

import dataclasses

import numpy as np
import pytest
import torch

from tt_hoptimus.api import HOptimus
from tt_hoptimus.reference.arch import HOPTIMUS0
from tt_hoptimus.reference.hoptimus import build_model, randomize_

ARCH = dataclasses.replace(HOPTIMUS0, dim=64, depth=1, heads=4, mlp_hidden=96)


@pytest.fixture(scope="module")
def api():
    return HOptimus(backend="cpu", weights="random", model=randomize_(build_model(ARCH), seed=0))


def test_embed_tiles_returns_one_cls_per_tile(api):
    tiles = [np.full((224, 224, 3), v, np.uint8) for v in (0, 128, 255)]
    out = api.embed_tiles(tiles)
    assert out.shape == (3, 64) and torch.isfinite(out).all()
    assert not torch.equal(out[0], out[2])


def test_embed_rejects_pixels_of_the_wrong_size(api):
    with pytest.raises(ValueError, match="224"):
        api.embed(torch.zeros(1, 3, 256, 256))


def test_non_finite_output_raises():
    m = HOptimus(backend="cpu", weights="random", model=lambda px: torch.full((px.shape[0], 8), float("nan")))
    with pytest.raises(FloatingPointError):
        m.embed(torch.zeros(1, 3, 224, 224))


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="backend"):
        HOptimus(backend="gpu")


def test_pinned_revision_is_the_card_weights_revision():
    from pathlib import Path

    yaml = pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[3] / "tt-model.yaml"
    if not path.is_file():
        pytest.skip("no tt-model.yaml next to code/ (installed package)")
    card = yaml.safe_load(path.read_text())
    assert HOptimus.DEFAULT_REVISION == card["weights"]["revision"]
