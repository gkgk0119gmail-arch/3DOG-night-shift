"""Characterization tests: they pin what the code does today, on tiny inputs, without Isaac Sim or a GPU.

    python -m pip install -r tests/requirements.txt && python -m pytest tests
"""

import importlib.util
import os
import sys
from pathlib import Path

# parameter.py reads these once, at import
os.environ.update(ARIADNE_NODE_RES="4.0", ARIADNE_NODE_PAD="360", ARIADNE_MAX_STEP="200", ARIADNE_UTIL3D="view")
os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ariadne3d"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from node_manager import NodeManager  # noqa: E402
from utils import MapInfo, get_frontier_in_map  # noqa: E402

FREE, OCCUPIED, UNKNOWN = 255, 1, 127


def load(path):
    """Imports a script by its path, without running its main()."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"script_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_main(monkeypatch):
    def run(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        return module.main()

    return run


@pytest.fixture
def room():
    """16 x 16 m, 0.4 m cells, origin (-8, -8): outer walls, a wall at y = 2 from x = -6 to 0, unknown for x > 4.2."""
    grid = np.full((41, 41), FREE)
    grid[:, 31:] = UNKNOWN
    grid[25, 5:21] = OCCUPIED
    grid[[0, -1], :] = OCCUPIED
    grid[:, [0, -1]] = OCCUPIED
    return MapInfo(grid, -8.0, -8.0, 0.4)


@pytest.fixture
def graph(room):
    """The node graph of the room as seen from its center: 9 nodes on a 4 m lattice."""
    manager = NodeManager()
    manager.update_graph(np.array([0.0, 0.0]), get_frontier_in_map(room), room, room)
    return manager


@pytest.fixture
def make_checkpoint(tmp_path):
    """Saves a small seeded checkpoint with the same keys as the published and the trained ones."""
    from model import PolicyNet, QNet

    def make(inputs=4, critics=True, **extra):
        torch.manual_seed(0)
        state = {"policy_model": PolicyNet(inputs, 128).state_dict(), **extra}
        if critics:
            state |= {"q_net1_model": QNet(inputs + 1, 128).state_dict(), "q_net2_model": QNet(inputs + 1, 128).state_dict()}
        path = tmp_path / "checkpoint.pth"
        torch.save(state, path)
        return path, state

    return make
