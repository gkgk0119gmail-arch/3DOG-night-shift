import pytest
from PIL import Image

from conftest import ROOT, load

script = load(ROOT / "tools" / "snapshots_to_gif.py")


@pytest.fixture
def run_dir(tmp_path):
    for name, color in (("map_002", "blue"), ("map_001", "red"), ("other", "white")):
        Image.new("RGB", (40, 20), color).save(tmp_path / f"{name}.png")
    return tmp_path


def frames(path):
    with Image.open(path) as gif:
        result = []
        for i in range(gif.n_frames):
            gif.seek(i)
            result.append((gif.convert("RGB").getpixel((5, 5)), gif.info["duration"]))
        return gif.size, result


def test_joins_snapshots_in_name_order(run_dir, run_main, capsys):
    run_main(script, run_dir, "--fps", 4, "--width", 80)
    assert frames(run_dir / "exploration.gif") == ((80, 40), [((255, 0, 0), 250), ((0, 0, 255), 250)])
    assert capsys.readouterr().out == f"wrote {run_dir}/exploration.gif (2 frames)\n"


def test_holds_the_final_map_for_two_seconds(run_dir, run_main, capsys):
    Image.new("RGB", (40, 20), (0, 255, 0)).save(run_dir / "final.png")
    run_main(script, run_dir, "--fps", 4)
    size, shown = frames(run_dir / "exploration.gif")
    assert size == (480, 240)
    assert shown[-1][0] == (0, 255, 0)
    assert "(10 frames)" in capsys.readouterr().out


def test_fails_without_snapshots(tmp_path, run_main):
    with pytest.raises(IndexError):
        run_main(script, tmp_path)
