import base64
import json

import numpy as np
import pytest

from conftest import ROOT, load

script = load(ROOT / "tools" / "map3d_viewer.py")


@pytest.fixture
def scan(tmp_path):
    folder = tmp_path / "scan_map3d"
    folder.mkdir()
    gt = np.array([[0.05, 0.05, 0.05], [0.15, 0.05, 0.05], [1.05, 0.05, 0.05]])
    np.savez(folder / "map3d_viewer.npz", scanned=gt[:2], gt=gt, covered=np.array([True, True, False]), traj=np.arange(8.0).reshape(2, 4))
    (folder / "map3d_metrics.json").write_text((ROOT / "results" / "map3d_tilt0_metrics.json").read_text())
    return folder


def page_data(folder):
    html = (folder / "map3d_viewer.html").read_text()
    assert "/*__DATA__*/null" not in html
    return json.JSONDecoder().raw_decode(html, html.index('{"grid"'))[0]


def voxels(text):
    return np.frombuffer(base64.b64decode(text), np.int16).reshape(-1, 3).tolist()


def test_writes_a_page_with_scanned_and_missed_voxels(scan, run_main, capsys):
    run_main(script, scan)
    data = page_data(scan)
    assert data["grid"] == 0.2
    np.testing.assert_allclose(data["origin"], [-0.15] * 3)
    assert voxels(data["scanned"]) == voxels(data["gtHit"]) == [[1, 1, 1]]
    assert voxels(data["gtMiss"]) == [[6, 1, 1]]
    assert np.frombuffer(base64.b64decode(data["traj"]), np.float32).tolist() == [0, 1, 2, 4, 5, 6]
    metrics = json.loads((scan / "map3d_metrics.json").read_text())
    assert data["metrics"] == {k: metrics[k] for k in data["metrics"]}
    assert data["cov2d"] == []
    assert "scanned 1 | GT 2 (50.0% scanned at 0.2 m) | path 2" in capsys.readouterr().out


def test_adds_2d_coverage_from_an_exploration_run(scan, run_main, tmp_path):
    rows = "".join(f"{i},{i / 300}\n" for i in range(301))
    (tmp_path / "exploration_log.csv").write_text("time_s,coverage\n" + rows)
    run_main(script, scan, "--exploration", tmp_path, "--grid", 0.5)
    data = page_data(scan)
    assert data["grid"] == 0.5
    assert (len(data["cov2d"]), data["cov2d"][1], data["cov2d"][-1]) == (152, [2.0, 2 / 300], [300.0, 1.0])


def test_ignores_an_exploration_folder_without_a_log(scan, run_main, tmp_path):
    run_main(script, scan, "--exploration", tmp_path / "missing")
    assert page_data(scan)["cov2d"] == []
