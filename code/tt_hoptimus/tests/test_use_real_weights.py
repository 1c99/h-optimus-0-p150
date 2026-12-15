"""The one-command switch to the real weights: the hoptimus0 plan fetches first and ends with the sim gates and the
negative control; the stand-in plan is the same path minus the fetch, so running it host-only tests the switch."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("use_real_weights",
                                              Path(__file__).resolve().parents[2] / "scripts" / "use_real_weights.py")
urw = sys.modules["use_real_weights"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(urw)


def names(weights, sim):
    return [s.name for s in urw.steps(weights, sim)]


def test_real_plan_fetches_then_reruns_every_check():
    assert names("hoptimus0", True) == ["fetch", "export", "goldens", "host_check", "sim_accurate_chained",
                                        "sim_fast_chained", "sim_accurate_perturbed", "sim_fast_perturbed"]
    for s in urw.steps("hoptimus0", True)[1:]:
        assert "hoptimus0" in s.argv


def test_standin_plan_is_the_same_path_without_fetch():
    assert names("standin", True) == names("hoptimus0", True)[1:]
    assert names("standin", False) == ["export", "goldens", "host_check"]
    assert all("hoptimus0" not in s.argv for s in urw.steps("standin", True))


def test_access_line_is_the_owner_instruction():
    assert urw.ACCESS.endswith("https://huggingface.co/bioptimus/H-optimus-0")


def test_sim_rows_keep_the_weights_apart(tmp_path):
    import json

    sim_results = importlib.util.spec_from_file_location("sim_results", Path(urw.__file__).parent / "sim_results.py")
    sr = importlib.util.module_from_spec(sim_results)
    sim_results.loader.exec_module(sr)
    for name, w in [("accurate.cmu1_t0.chained.json", "standin"), ("accurate.cmu1_t0.hoptimus0.chained.json", "hoptimus0")]:
        (tmp_path / name).write_text(json.dumps({"weights": w}))
    r = sr.rows("chained", tmp_path)
    assert sorted(r) == ["accurate.cmu1_t0.hoptimus0", "accurate.cmu1_t0.standin"]
    assert r["accurate.cmu1_t0.hoptimus0"]["weights"] == "hoptimus0"


def fake_run(rcs, calls):
    import subprocess

    def run(argv, **kw):
        calls.append(argv)
        name = next((k for k in rcs if k in " ".join(map(str, argv))), None)
        return subprocess.CompletedProcess(argv, rcs.get(name, 0))
    return run


def test_switch_refuses_to_finish_on_an_unexpected_verdict(monkeypatch, capsys):
    import pytest

    calls = []
    monkeypatch.setattr(urw.subprocess, "run", fake_run({"--profile accurate --sample cmu1_t0 --mode chained": 3}, calls))
    monkeypatch.setattr(urw, "verdicts", lambda w: [("accurate.chained", "FAIL"), ("fast.chained", "XFAIL"),
                                                     ("accurate.perturbed", "PASS")])
    monkeypatch.setattr(urw, "render_sim_results", lambda env: None)
    monkeypatch.setattr(sys, "argv", ["use_real_weights.py", "--weights", "standin"])
    with pytest.raises(SystemExit) as e:
        urw.main()
    assert e.value.code not in (0, None)
    out = capsys.readouterr().out
    assert "FAIL accurate.chained" in out and "XFAIL fast.chained" in out
    assert any("test_gates_evidence.py" in " ".join(map(str, a)) for a in calls), "the evidence suite never ran"


def test_switch_finishes_when_every_verdict_matches(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(urw.subprocess, "run", fake_run({"--profile fast": 3}, calls))
    monkeypatch.setattr(urw, "verdicts", lambda w: [("accurate.chained", "PASS"), ("fast.chained", "XFAIL"),
                                                     ("accurate.perturbed", "PASS")])
    monkeypatch.setattr(urw, "render_sim_results", lambda env: None)
    monkeypatch.setattr(sys, "argv", ["use_real_weights.py", "--weights", "standin"])
    urw.main()
    assert "PASS accurate.perturbed" in capsys.readouterr().out


def test_switch_stops_on_a_crashed_sim_step(monkeypatch):
    import pytest

    monkeypatch.setattr(urw.subprocess, "run", fake_run({"--profile accurate --sample cmu1_t0 --mode chained": 1}, []))
    monkeypatch.setattr(sys, "argv", ["use_real_weights.py", "--weights", "standin"])
    with pytest.raises(SystemExit, match="sim_accurate_chained failed"):
        urw.main()


def test_verdicts_read_the_committed_results():
    v = dict(urw.verdicts("standin"))
    assert v == {"accurate.chained": "PASS", "fast.chained": "PASS", "accurate.perturbed": "PASS", "fast.perturbed": "PASS"}
    assert dict(urw.verdicts("hoptimus0")) == {c: "MISSING" for c in v}


def fake_checkpoint(tmp_path, monkeypatch, rows):
    import torch

    import huggingface_hub
    from tt_hoptimus.reference import hoptimus

    d = tmp_path / "h-optimus-0"
    d.mkdir()
    torch.save({"blocks.0.mlp.fc1.weight": torch.zeros(rows, 1)}, d / "pytorch_model.bin")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, f, revision, local_dir: str(d / f))
    monkeypatch.setitem(hoptimus.WEIGHT_FILES, "hoptimus0", str(tmp_path / "elsewhere" / "pytorch_model.bin"))


def test_fetch_checks_the_downloaded_file_against_the_arch(tmp_path, monkeypatch, capsys):
    import pytest

    from tt_hoptimus.reference.arch import HOPTIMUS0

    fake_checkpoint(tmp_path, monkeypatch, 3)
    with pytest.raises(SystemExit, match="does not fit arch"):
        urw.fetch()
    rows = 2 * HOPTIMUS0.mlp_hidden if HOPTIMUS0.mlp == "swiglu" else HOPTIMUS0.mlp_hidden
    torch_path = tmp_path / "h-optimus-0" / "pytorch_model.bin"
    import torch
    torch.save({"blocks.0.mlp.fc1.weight": torch.zeros(rows, 1)}, torch_path)
    urw.fetch()
    assert f'"mlp": "{HOPTIMUS0.mlp}"' in capsys.readouterr().out


def test_fetch_rejects_a_custom_weight_file_name(tmp_path, monkeypatch):
    import pytest

    from tt_hoptimus.reference import hoptimus

    fake_checkpoint(tmp_path, monkeypatch, 3)
    monkeypatch.setitem(hoptimus.WEIGHT_FILES, "hoptimus0", str(tmp_path / "mine.bin"))
    with pytest.raises(SystemExit, match="pytorch_model.bin"):
        urw.fetch()
