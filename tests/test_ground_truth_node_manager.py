import numpy as np
import pytest
import torch
from ground_truth_node_manager import GroundTruthNodeManager
from utils import MapInfo

import conftest


@pytest.fixture
def truth(graph, room):
    """The same room with the unknown strip known to be free."""
    grid = room.map.copy()
    grid[1:-1, 31:-1] = conftest.FREE
    return GroundTruthNodeManager(graph, MapInfo(grid, -8.0, -8.0, 0.4))


def test_observation_shapes_and_padding(truth):
    nodes, node_mask, edge_mask, current, edges, edge_mask_padding = truth.get_ground_truth_observation(np.array([0.0, 0.0]))
    assert [tuple(t.shape) for t in (nodes, node_mask, edge_mask, current, edges, edge_mask_padding)] == [
        (1, 360, 5), (1, 1, 360), (1, 360, 360), (1, 1, 1), (1, 25, 1), (1, 1, 25)]
    assert node_mask[0, 0].tolist() == [0] * 9 + [1] * 351
    assert torch.count_nonzero(nodes[0, 9:]) == 0
    assert edge_mask[0, 9:].min() == 1


@pytest.mark.parametrize("location", [(0.0, 0.0), (-4.0, 4.0), (4.0, -4.0)])
def test_observation_is_centered_on_the_robot(truth, location):
    nodes, _, edge_mask, current, edges, edge_padding = truth.get_ground_truth_observation(np.array(location))
    index = current.item()
    assert tuple(truth.ground_truth_node_coords[index]) == location
    assert nodes[0, index, :2].tolist() == [0.0, 0.0]
    relative = (truth.ground_truth_node_coords - np.array(location)) / 80 / 2
    np.testing.assert_allclose(nodes[0, :9, :2].numpy(), relative, atol=1e-6)
    # the current edges are the robot's neighbors, itself included and masked
    neighbors = torch.nonzero(edge_mask[0, index] == 0).flatten().tolist()
    assert edges.flatten().tolist() == neighbors + [0] * (25 - len(neighbors))
    assert edge_padding.flatten().tolist() == [int(i == index) for i in neighbors] + [1] * (25 - len(neighbors))


def test_observation_carries_utility_and_explored_flags(truth):
    nodes, *_ = truth.get_ground_truth_observation(np.array([0.0, 0.0]))
    assert sorted((nodes[0, :9, 2] * 62).round().int().tolist()) == [9, 14, 16, 19, 19, 19, 19, 19, 19]
    assert nodes[0, :9, 3].tolist() == [1.0] * 9
    assert nodes[0, :9, 4].tolist() == [0.0] * 9
