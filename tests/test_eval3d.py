import json

import eval3d
import pytest


def test_evaluates_a_checkpoint_on_a_generated_warehouse(make_checkpoint, run_main, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ARIADNE_MAX_STEP", "2")  # main() sets it for its workers; this restores it
    path, _ = make_checkpoint(4)
    out = tmp_path / "new" / "eval"

    run_main(eval3d, path, "--world", "proc", "--n", 1, "--workers", 1, "--max_step", 2, "--out", out)

    assert [p.name for p in out.iterdir()] == ["eval_proc_tilt15.json"]
    result = json.loads((out / "eval_proc_tilt15.json").read_text())
    assert list(result) == ["summary", "per_map"]
    summary = result["summary"][str(path)]
    episode = result["per_map"][str(path)]["5600"]
    assert set(summary) == set(eval3d.KEYS) - {"turn_total_rad"} | {"turn_total_deg"}
    assert (summary["steps"], summary["done_2d"]) == (2, 0)
    assert 0 < summary["explored_rate"] < 0.5
    assert summary["coverage_3d"] == pytest.approx(episode["coverage_3d"])
    assert "1 maps evaluated by every checkpoint (tilt 15.0 deg, world proc, node spacing 4.0 m, greedy)" in capsys.readouterr().out
