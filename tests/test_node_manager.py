import numpy as np
import pytest

NO_PATH = ([], 1e8)


def test_graph_links_nodes_that_see_each_other(graph):
    nodes = {tuple(n.data.coords.tolist()): n.data for n in graph.nodes_dict}
    assert {k: n.utility for k, n in nodes.items()} == {
        (-4.0, -4.0): 16, (-4.0, 0.0): 14, (-4.0, 4.0): 9, (0.0, -4.0): 19, (0.0, 0.0): 19, (0.0, 4.0): 19,
        (4.0, -4.0): 19, (4.0, 0.0): 19, (4.0, 4.0): 19}
    assert nodes[(-4.0, 4.0)].neighbor_set == {(-4.0, 4.0), (0.0, 4.0), (4.0, 4.0)}  # the wall hides the rest
    assert (4.0, 4.0) in nodes[(0.0, 0.0)].neighbor_set


def test_a_star_goes_around_the_wall(graph):
    path, length = graph.a_star((-4.0, 0.0), (-4.0, 4.0))
    assert length == pytest.approx(17.66)
    assert path[-1] == (-4.0, 4.0)
    assert (-4.0, 0.0) not in path
    assert graph.a_star((0.0, 0.0), (0.0, 0.0)) == ([], 0)


def test_a_star_reports_a_missing_start_without_raising(graph, capsys):
    assert graph.a_star((100.0, 0.0), (0.0, 0.0)) == NO_PATH
    assert capsys.readouterr().out == "(100.0, 0.0)\n"


def test_a_star_reports_a_missing_destination_without_raising(graph, capsys):
    assert graph.a_star((0.0, 0.0), (100.0, 0.0)) == NO_PATH
    assert capsys.readouterr().out == ""


def test_a_star_stops_past_the_distance_limit(graph):
    assert graph.a_star((-4.0, 0.0), (-4.0, 4.0), max_dist=1) == NO_PATH


def test_dijkstra_finds_the_same_distance(graph, capsys):
    dist, prev = graph.Dijkstra((-4.0, 0.0))
    path, length = graph.get_Dijkstra_path_and_dist(dist, prev, (-4.0, 4.0))
    assert length == pytest.approx(17.66)
    assert path[-1] == (-4.0, 4.0)
    assert graph.get_Dijkstra_path_and_dist(dist, prev, (100.0, 0.0)) == NO_PATH
    assert "not in Dijkstra graph" in capsys.readouterr().out


def test_removed_node_leaves_its_neighbors(graph):
    node = graph.nodes_dict.find((-4.0, 4.0)).data
    node.set_visited()
    assert (node.visited, node.utility, node.observable_frontiers) == (1, 0, set())
    assert graph.h((0, 0), (3, 4)) == 5.0
    assert graph.check_node_exist_in_dict(np.array([50.0, 50.0])) is None
