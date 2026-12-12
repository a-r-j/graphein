"""Tests for graph-level structural features."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from graphein.protein.features.graph.structure import (
    add_radius_of_gyration,
    radius_of_gyration,
)
from graphein.protein.graphs import construct_graph

DATA_PATH = Path(__file__).parent / "test_data"


def _point_graph(elements, coords):
    G = nx.Graph()
    for i, (element, coord) in enumerate(zip(elements, coords)):
        G.add_node(i, element_symbol=element, coords=np.asarray(coord))
    return G


def test_radius_of_gyration_two_atoms():
    # Two equal masses 4 A apart: each is 2 A from the centre of mass
    G = _point_graph(["C", "C"], [[11.0, -3.0, 7.0], [15.0, -3.0, 7.0]])
    assert radius_of_gyration(G) == pytest.approx(2.0)


def test_radius_of_gyration_mass_weighted():
    # Rg^2 = sum_i m_i |r_i - r_com|^2 / sum_i m_i
    elements = ["C", "N", "O", "S"]
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.0, 1.0], [-1.0, 1.0, 3.0]]
    )
    G = _point_graph(elements, coords)
    masses = np.array([12.011, 14.007, 15.999, 32.06])
    com = masses @ coords / masses.sum()
    expected = np.sqrt(
        masses @ ((coords - com) ** 2).sum(axis=1) / masses.sum()
    )
    assert radius_of_gyration(G) == pytest.approx(expected, rel=1e-3)


def test_radius_of_gyration_translation_invariant():
    G = construct_graph(path=str(DATA_PATH / "1lds.pdb"))
    coords = np.array([d["coords"] for _, d in G.nodes(data=True)])
    expected = np.sqrt(((coords - coords.mean(axis=0)) ** 2).sum(1).mean())
    rg = radius_of_gyration(G)
    # CA-only graph: all masses equal
    assert rg == pytest.approx(expected)

    for _, d in G.nodes(data=True):
        d["coords"] = d["coords"] + np.array([100.0, -50.0, 25.0])
    assert radius_of_gyration(G) == pytest.approx(rg)


def test_radius_of_gyration_round():
    G = _point_graph(["C", "C"], [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert radius_of_gyration(G, round=True) == 0.866
    add_radius_of_gyration(G, round=True)
    assert G.graph["radius_of_gyration"] == 0.866
