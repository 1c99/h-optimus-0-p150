import dataclasses

import pytest
import torch

from tt_hoptimus.reference.arch import HOPTIMUS0

torch.set_num_threads(4)


@pytest.fixture(params=["swiglu", "gelu"])
def tiny_arch(request):
    """The H-optimus-0 layout (registers, LayerScale, no_embed_class) at test size."""
    hidden = 96 if request.param == "swiglu" else 256
    return dataclasses.replace(HOPTIMUS0, img=56, dim=64, depth=2, heads=4, mlp=request.param, mlp_hidden=hidden)
