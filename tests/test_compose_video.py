import imageio.v2 as iio
import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, load

script = load(ROOT / "tools" / "compose_video.py")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "in.mp4"
    with iio.get_writer(path, fps=10, codec="libx264", macro_block_size=1) as writer:
        for _ in range(4):
            writer.append_data(np.full((96, 128, 3), 200, np.uint8))
    return path


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (40, 20), (255, 0, 0)).save(folder / "map_0.0s.png")
    Image.new("RGB", (40, 20), (0, 0, 255)).save(folder / "map_0.2s.png")
    return folder


def test_shows_the_newest_panel_beside_each_frame(video, images, run_main, tmp_path, capsys):
    out = tmp_path / "out.mp4"
    run_main(script, video, images, out, "--fps", 10)
    frames = [np.asarray(f) for f in iio.get_reader(out)]
    assert [f.shape for f in frames] == [(144, 256, 3)] * 4
    assert [int(np.argmax(f[118, 190])) for f in frames] == [0, 0, 2, 2]  # red until 0.2 s, then blue
    assert all(abs(int(f[100, 60, 0]) - 200) < 12 for f in frames)  # the clip itself
    assert "4 frames, 0.4 s clip (0.4 s sim)" in capsys.readouterr().out


def test_speed_skips_frames(video, images, run_main, tmp_path, capsys):
    run_main(script, video, images, tmp_path / "fast.mp4", "--fps", 10, "--speed", 2)
    assert "2 frames, 0.2 s clip (0.4 s sim)" in capsys.readouterr().out


def test_stops_without_matching_images(video, images, run_main, tmp_path):
    with pytest.raises(SystemExit, match=r"no tile_\*s\.png images"):
        run_main(script, video, images, tmp_path / "out.mp4", "--prefix", "tile_")
