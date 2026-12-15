"""Per-stage gates on a device or ttsim (marker `device`; run through ./sim.sh). Each case takes 30-60 sim-minutes."""

import json

import pytest

ttnn = pytest.importorskip("ttnn")

from tt_hoptimus.reference.hoptimus import DATA  # noqa: E402
from tt_hoptimus.stage_check import GATES, run_case, run_poison, verdict  # noqa: E402
from tt_hoptimus.tt.device import open_p150  # noqa: E402
from tt_hoptimus.tt.weights import LazyState  # noqa: E402

pytestmark = pytest.mark.device
G = json.loads(GATES.read_text())


@pytest.fixture(scope="module")
def device():
    with open_p150() as d:
        yield d


@pytest.fixture(scope="module")
def sd():
    return LazyState(str(DATA / "weights" / "standin-224.safetensors"))


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_chained_passes_gates(device, sd, profile):
    """Same expectation as the committed evidence (test_gates_evidence.py): an unfrozen profile's miss is xfail."""
    r = run_case(device, sd, profile, "cmu1_t0", "chained")
    v = verdict(r, G)
    if v == "XFAIL":
        pytest.xfail(f"{profile} targets not met yet: {r['gate_failures']}")
    assert v == "PASS", r["gate_failures"]


def test_perturbed_weights_fail_gates(device, sd):
    """The negative control on the frozen profile, as committed in eval/sim/accurate.cmu1_t0.perturbed.json."""
    r = run_case(device, sd, "accurate", "cmu1_t0", "perturbed")
    assert verdict(r, G) == "PASS", "5 % weight noise passed every gate"


def test_pad_keys_are_masked(device, sd):
    """Finite pad rows must not reach the 261 real rows; the NaN positive control must land, as NaN or (on ttsim)
    as huge finite values, the same rule as test_gates_evidence.test_poisoned_pad_rows_do_not_leak."""
    r = run_poison(device, sd, "accurate", "cmu1_t0")
    assert r["finite_30"]["max_abs_diff_real_rows"] == 0.0
    assert r["nan"]["nan_count"] > 0 or r["nan"]["max_abs_diff_real_rows"] > 1e3
