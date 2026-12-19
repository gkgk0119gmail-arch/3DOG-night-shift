import numpy as np
import pytest

from conftest import ROOT, load

module = load(ROOT / "go2_lab" / "exploration" / "dense_planner.py")


@pytest.fixture
def ros_grid(room):
    grid = np.full(room.map.shape, -1)
    grid[room.map == 255] = 0
    grid[room.map == 1] = 100
    return grid


def make_planner(path, grid, xy=(0.3, -0.2)):
    planner = module.DensePlanner(str(path))
    planner.update_map(grid, (-8.0, -8.0))
    planner.update_location(xy)
    return planner


@pytest.mark.parametrize("inputs", [4, 6])
def test_plans_to_a_neighbor_and_keeps_the_target_until_it_is_reached(make_checkpoint, ros_grid, inputs):
    path, state = make_checkpoint(inputs)
    planner = make_planner(path, ros_grid)
    assert planner.uses_3d is (inputs > 4)
    for name, value in planner.robot.policy_net.state_dict().items():
        assert value.equal(state["policy_model"][name])
    planner.update_3d(0.0, np.ones((20, 20), np.float32), 0.0)

    target = planner.plan()

    assert planner.location.tolist() == [0.0, 0.0]
    neighbors = planner.robot.node_manager.nodes_dict.find((0.0, 0.0)).data.neighbor_set
    assert tuple(target) in neighbors - {(0.0, 0.0)}
    assert planner.decisions == 1
    assert planner.plan() is target  # still walking
    planner.update_location(target + 0.5)
    planner.plan()
    assert planner.decisions == 2
    assert planner.location.tolist() == target.tolist()


def test_stops_when_nothing_is_left_to_explore(make_checkpoint, ros_grid):
    ros_grid[1:-1, 31:-1] = 0
    planner = make_planner(make_checkpoint(4)[0], ros_grid)
    assert planner.plan() is None
    assert planner.done and planner.done_2d
    coords, utility, _, frontier = planner.graph()
    assert len(coords) == 9 and utility.sum() == 0 and frontier.shape == (0, 2)


def test_waits_without_a_map_and_fails_without_a_checkpoint(make_checkpoint, tmp_path):
    planner = module.DensePlanner(str(make_checkpoint(4)[0]))
    assert planner.plan() is None and not planner.done
    with pytest.raises(FileNotFoundError):
        module.DensePlanner(str(tmp_path / "missing.pth"))
