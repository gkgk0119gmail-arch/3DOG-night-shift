import numpy as np
import pytest
import utils

import conftest


def test_cells_and_coordinates_convert_both_ways(room):
    assert utils.get_cell_position_from_coords(np.array([0.0, 4.0]), room).tolist() == [20, 30]
    assert utils.get_coords_from_cell_position(np.array([20, 30]), room).tolist() == [0.0, 4.0]
    many = np.array([[-8.0, -8.0], [4.0, 0.4]])
    assert utils.get_cell_position_from_coords(many, room).tolist() == [[0, 0], [30, 21]]
    assert utils.get_coords_from_cell_position(np.array([[0, 0], [30, 21]]), room).tolist() == many.tolist()
    with pytest.raises(AssertionError):
        utils.get_cell_position_from_coords(np.array([-9.0, 0.0]), room)


def test_free_area_lists_every_free_cell_row_by_row(room):
    coords = utils.get_free_area_coords(room)
    expected = [[round(x * 0.4 - 8, 1), round(y * 0.4 - 8, 1)] for y in range(41) for x in range(41) if room.map[y, x] == conftest.FREE]
    assert len(expected) == 1154
    assert coords.tolist() == expected


def test_free_area_of_a_map_without_free_cells_is_empty():
    empty = utils.MapInfo(np.full((3, 3), conftest.UNKNOWN), 0.0, 0.0, 0.4)
    assert utils.get_free_area_coords(empty).shape == (0, 2)


def test_frontier_is_the_free_edge_of_the_unknown_area(room):
    frontier = utils.get_frontier_in_map(room)
    assert len(frontier) == 19
    assert {x for x, _ in frontier} == {4.0}
    assert (min(y for _, y in frontier), max(y for _, y in frontier)) == (-7.2, 7.2)


def test_frontier_needs_two_unknown_neighbors_and_not_all_eight():
    grid = np.full((7, 7), conftest.FREE)
    assert utils.get_frontier_in_map(utils.MapInfo(grid, 0.0, 0.0, 0.4)) == set()
    grid[3, 3] = conftest.UNKNOWN  # every neighbor sees one unknown cell
    assert utils.get_frontier_in_map(utils.MapInfo(grid, 0.0, 0.0, 0.4)) == set()
    grid[3, 4] = conftest.UNKNOWN
    assert utils.get_frontier_in_map(utils.MapInfo(grid, 0.0, 0.0, 0.4)) == {(1.2, 0.8), (1.6, 0.8), (1.2, 1.6), (1.6, 1.6)}
    island = np.full((5, 5), conftest.UNKNOWN)
    island[2, 2] = conftest.FREE  # eight unknown neighbors
    assert utils.get_frontier_in_map(utils.MapInfo(island, 0.0, 0.0, 0.4)) == set()


def test_updating_nodes_are_the_connected_lattice_points(room):
    lattice = [[x, y] for x in (-4.0, 0.0, 4.0) for y in (-4.0, 0.0, 4.0)]
    nodes, connected = utils.get_updating_node_coords(np.array([0.0, 0.0]), room)
    assert nodes.tolist() == lattice
    assert connected.sum() == 1154
    nodes, connected = utils.get_updating_node_coords(np.array([0.0, 0.0]), room, check_connectivity=False)
    assert nodes.tolist() == lattice
    assert connected is None


def test_collision_means_a_wall_or_unknown_cell_on_the_line(room):
    west = np.array([-4.0, 0.0])
    assert utils.check_collision(west, np.array([4.0, 0.0]), room) is False
    assert utils.check_collision(west, np.array([-4.0, 4.0]), room) is True
    assert utils.check_collision(west, np.array([7.2, 0.0]), room) is True


def test_make_gif_keeps_only_the_last_frame(tmp_path):
    import imageio.v2 as iio

    frames = [str(tmp_path / f"{i}.png") for i in range(3)]
    for i, frame in enumerate(frames):
        iio.imwrite(frame, np.full((8, 8, 3), 80 * i, np.uint8))
    utils.make_gif(str(tmp_path), 7, frames, 0.98765)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2.png", "7_explored_rate_0.9877.gif"]
