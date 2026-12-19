import json
import shutil

import pytest
from PIL import Image

from conftest import ROOT, load

pytestmark = pytest.mark.filterwarnings("ignore:Glyph .* missing from font")  # no Korean font needed


@pytest.fixture
def script(tmp_path):
    """A copy, because it writes to figures/ beside its own folder."""
    (tmp_path / "repo" / "tools").mkdir(parents=True)
    return load(shutil.copy(ROOT / "tools" / "make_figures.py", tmp_path / "repo" / "tools"))


@pytest.fixture
def inputs(tmp_path):
    exploration, map3d = tmp_path / "exploration", tmp_path / "map3d"
    exploration.mkdir()
    map3d.mkdir()
    (exploration / "exploration_log.csv").write_text("time_s,coverage\n0,0.25\n10,0.5\n20,1.5\n")
    Image.new("RGB", (40, 20), "red").save(exploration / "map_39.0s.png")
    shutil.copy(ROOT / "results" / "map3d_tilt0_metrics.json", map3d / "map3d_metrics.json")
    return ["--exploration", exploration, "--map3d", map3d]


def test_draws_all_figures_from_the_given_files(script, inputs, run_main, monkeypatch, tmp_path):
    figures = []
    monkeypatch.setattr(script.plt, "close", figures.append)
    run_main(script, *inputs, "--mount", ROOT / "results" / "mount_study.json")

    written = sorted((tmp_path / "repo" / "figures").iterdir())
    assert [p.name for p in written] == [
        "fig1_ariadne_pipeline.png", "fig2_ariadne_snapshot.png", "fig3_paper_vs_ours.png", "fig4_2d_vs_3d.png", "fig5_lidar_mount_tilt.png"]
    assert {Image.open(p).size for p in written} == {(1920, 1080)}

    metrics = json.loads((ROOT / "results" / "map3d_tilt0_metrics.json").read_text())
    coverage_2d, coverage_3d, *_ = figures[3].axes[0].lines
    assert coverage_2d.get_xydata().tolist() == [[0, 25], [10, 50], [20, 100]]  # capped at 100 %
    assert coverage_3d.get_xydata().tolist() == [[t, 100 * c] for t, c in metrics["coverage_3d_curve"]]
    bars = [bar.get_width() for bar in figures[3].axes[1].patches]
    assert bars == [100 * band["coverage"] for band in metrics["bands"].values()]
    study = json.loads((ROOT / "results" / "mount_study.json").read_text())
    tilts = sorted(int(k[5:]) for k in study if k.startswith("pitch"))
    bound = next(line for line in figures[4].axes[0].lines if list(line.get_xdata()) == tilts)
    assert bound.get_ydata().tolist() == [100 * study[f"pitch{t}"]["bound"]["all"] for t in tilts]


def test_skips_the_mount_figure_without_a_study(script, inputs, run_main, tmp_path):
    run_main(script, *inputs, "--mount", tmp_path / "missing.json")
    assert len(list((tmp_path / "repo" / "figures").iterdir())) == 4
