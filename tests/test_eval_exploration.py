import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, load

script = load(ROOT / "tools" / "eval_exploration.py")
EFFICIENCY = """efficiency (relative to final coverage, end t=30s, distance 14m):
  50%: 10s/5m   75%: 20s/9m   90%: 30s/14m   95%: 30s/14m   99%: 30s/14m
"""


@pytest.fixture
def run_dir(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "exploration_log.csv").write_text("time_s,coverage,distance_m\n0,0.1,0\n10,0.6,5\n20,0.8,9\n30,1.0,14\n")
    return folder


def test_prints_only_efficiency_without_a_map(run_dir, run_main, capsys):
    run_main(script, run_dir)
    assert capsys.readouterr().out == "no final_map.npz (older run): efficiency only\n" + EFFICIENCY


def test_prints_nothing_for_an_empty_log(run_dir, capsys):
    (run_dir / "exploration_log.csv").write_text("time_s,coverage,distance_m\n")
    script.efficiency(str(run_dir))
    assert capsys.readouterr().out == ""


def test_compares_the_map_with_the_ground_truth(run_dir, run_main, tmp_path, capsys):
    truth = np.full((80, 80), 255, np.uint8)  # 8 x 8 m at 0.1 m, indexed [x, y]
    truth[40:44] = 0  # a wall in column 10 of the run grid
    np.savez(tmp_path / "gt.npz", grid=truth, origin=np.zeros(2), resolution=0.1)
    grid = np.zeros((20, 20), int)
    grid[:, 10] = 100
    grid[:, 15:] = -1  # a quarter never seen
    grid[0, 0] = 100  # an obstacle that is not there
    np.savez(run_dir / "final_map.npz", grid=grid, origin=np.zeros(2), cell=0.4)

    run_main(script, run_dir, "--gt", tmp_path / "gt.npz", "--bounds", 0, 0, 8, 8)

    out = capsys.readouterr().out
    assert "occupied precision 95.2%   occupied recall 100.0%   false-free 0.00%   coverage 73.7%" in out
    assert EFFICIENCY in out
    image = Image.open(run_dir / "map_eval.png")
    assert image.size == (80, 80)
    assert image.getpixel((0, 79)) == (230, 120, 0)  # spurious, with y flipped
    assert image.getpixel((42, 40)) == (30, 30, 30)  # correct wall
