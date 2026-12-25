"""Functions for working with Protein Structure Graphs. Based on tests written by Eric Ma in PIN Library"""

import copy
import warnings
from functools import partial
from itertools import product

# %%
# Graphein
# Author: Arian Jamasb <arian@jamasb.io>, Eric Ma, Charlie Harris
# License: MIT
# Project Website: https://github.com/a-r-j/graphein
# Code Repository: https://github.com/a-r-j/graphein
from pathlib import Path
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import graphein.protein as gp
from graphein.protein.config import ProteinGraphConfig
from graphein.protein.edges import distance
from graphein.protein.edges.distance import (
    INFINITE_DIST,
    add_aromatic_sulphur_interactions,
    add_cation_pi_interactions,
    add_distance_threshold,
    add_distance_window,
    add_hydrogen_bond_interactions,
    add_k_nn_edges,
    add_peptide_bonds,
    add_salt_bridges,
    add_sequence_distance_edges,
    add_vdw_clashes,
    add_vdw_interactions,
    compute_distmat,
    filter_distmat,
    get_edges_by_bond_type,
    get_interacting_atom_pairs,
    get_interacting_atoms,
    get_ring_atoms,
    get_ring_centroids,
)
from graphein.protein.edges.intramolecular import peptide_bonds
from graphein.protein.graphs import construct_graph, read_pdb_to_dataframe
from graphein.protein.resi_atoms import (
    AA_RING_ATOMS,
    AROMATIC_RESIS,
    CATION_RESIS,
    HYDROGEN_BOND_ACCEPTORS,
    HYDROGEN_BOND_DONORS,
    HYDROPHOBIC_RESIS,
    NEG_AA,
    PI_RESIS,
    POS_AA,
    RESI_THREE_TO_1,
    SALT_BRIDGE_ANIONS,
    SALT_BRIDGE_CATIONS,
    SULPHUR_RESIS,
    VDW_RADII,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "test_data" / "4hhb.pdb"


def generate_graph():
    """Generate PDB network.
    This is a helper function.
    """
    return construct_graph(path=str(DATA_PATH))


@pytest.fixture(scope="module")
def net():
    """Generate proteingraph from 2VUI.pdb."""
    return generate_graph()


@pytest.fixture()
def pdb_df():
    """Generate pdb_df from 2VIU.pdb."""
    return read_pdb_to_dataframe(DATA_PATH)


def test_nodes_are_strings(net):
    """
    Checks to make sure that the nodes are a string.
    For expediency, checks only 1/4 of the nodes.
    """
    for n in net.nodes():
        assert isinstance(n, str)


def test_add_hydrophobic_interactions(net):
    """Test the function add_hydrophobic_interactions_."""
    resis = get_edges_by_bond_type(net, "hydrophobic")
    for r1, r2 in resis:
        assert net.nodes[r1]["residue_name"] in HYDROPHOBIC_RESIS
        assert net.nodes[r2]["residue_name"] in HYDROPHOBIC_RESIS


def test_add_disulfide_interactions(net):
    """Test the function add_disulfide_interactions_."""
    resis = get_edges_by_bond_type(net, "disulfide")

    for r1, r2 in resis:
        assert net.nodes[r1]["residue_name"] == "CYS"
        assert net.nodes[r2]["residue_name"] == "CYS"


@pytest.mark.skip(reason="Not yet implemented.")
def test_delaunay_triangulation(net):
    """
    Test delaunay triangulation.
    I am including this test here that always passes because I don't know how
    best to test it. The code in pin.py uses scipy's delaunay triangulation.
    """


def _hbond_graph(
    granularity: str,
    df: pd.DataFrame | None = None,
    config_kwargs: dict | None = None,
    **kwargs,
) -> nx.Graph:
    config = ProteinGraphConfig(
        granularity=granularity,
        **(config_kwargs or {}),
        edge_construction_functions=[
            partial(add_hydrogen_bond_interactions, **kwargs)
        ],
    )
    if df is not None:
        return construct_graph(config=config, df=df, name="4hhb")
    return construct_graph(config=config, path=str(DATA_PATH))


def _is_donor(node: dict) -> bool:
    res, atom = node["residue_name"], node["atom_type"]
    if atom == "N":
        return RESI_THREE_TO_1.get(res) != "P"
    return atom in HYDROGEN_BOND_DONORS.get(res, {})


def _is_acceptor(node: dict) -> bool:
    res, atom = node["residue_name"], node["atom_type"]
    return atom in {"O", "OXT"} or atom in HYDROGEN_BOND_ACCEPTORS.get(res, {})


def _residue(node_id: str) -> str:
    """Residue ID of an atom node ID (i.e. drop the trailing atom name)."""
    return node_id.rsplit(":", 1)[0]


def _peptide_bonded(g: nx.Graph, res_1: str, res_2: str) -> bool:
    """Whether the C of one residue is bonded (<= 2A) to the N of the other."""
    for c_res, n_res in ((res_1, res_2), (res_2, res_1)):
        c, n = f"{c_res}:C", f"{n_res}:N"
        if c in g and n in g:
            dist = np.linalg.norm(g.nodes[c]["coords"] - g.nodes[n]["coords"])
            if dist <= 2:
                return True
    return False


def test_add_hydrogen_bond_interactions_atom_graph():
    """Each atomic hbond edge links a donor and acceptor in different residues.

    Regression test for #437: previously only exact matches on truncated atom
    names were used and backbone atoms were never considered.
    """
    g = _hbond_graph("atom")
    edges = get_edges_by_bond_type(g, "hbond")
    assert len(edges) > 0

    for u, v in edges:
        a, b = g.nodes[u], g.nodes[v]
        assert (_is_donor(a) and _is_acceptor(b)) or (
            _is_donor(b) and _is_acceptor(a)
        )
        assert _residue(u) != _residue(v)
        assert np.linalg.norm(a["coords"] - b["coords"]) <= 3.5
        # Covalent geometry alone puts these ~2.3A (N-O across a peptide
        # bond) and ~3A (Ser OG(i)-N(i+1)) apart, so they are excluded.
        if {a["atom_type"], b["atom_type"]} <= {"N", "O", "OXT"}:
            assert not _peptide_bonded(g, _residue(u), _residue(v))
        for x, y in ((u, v), (v, u)):
            if (
                g.nodes[x]["atom_type"] in {"OG", "OG1"}
                and g.nodes[y]["atom_type"] == "N"
            ):
                assert not _peptide_bonded(g, _residue(x), _residue(y))

    # Backbone-backbone hydrogen bonds should be found (e.g. alpha helices).
    assert any(
        g.nodes[u]["atom_type"] in {"N", "O"}
        and g.nodes[v]["atom_type"] in {"N", "O"}
        for u, v in edges
    )


def test_add_hydrogen_bond_interactions_residue_graph():
    """Residue-level hbonds are the atomic hbonds mapped onto residues."""
    atom_edges = {
        frozenset((_residue(u), _residue(v)))
        for u, v in get_edges_by_bond_type(_hbond_graph("atom"), "hbond")
    }
    residue_edges = {
        frozenset(e)
        for e in get_edges_by_bond_type(_hbond_graph("CA"), "hbond")
    }
    assert len(residue_edges) > 0
    assert residue_edges == atom_edges


@pytest.mark.parametrize(
    "hbond_types", [["bb-bb"], ["bb-sc"], ["sc-sc"], ["bb-sc", "sc-sc"]]
)
def test_add_hydrogen_bond_interactions_types(hbond_types):
    """Only the requested backbone/side chain hydrogen bond types are added."""
    g = _hbond_graph("atom", hbond_types=hbond_types)
    edges = get_edges_by_bond_type(g, "hbond")
    assert len(edges) > 0
    for u, v in edges:
        n_backbone = sum(
            g.nodes[n]["atom_type"] in {"N", "O", "OXT"} for n in (u, v)
        )
        assert {0: "sc-sc", 1: "bb-sc", 2: "bb-bb"}[n_backbone] in hbond_types


def test_add_hydrogen_bond_interactions_invalid_type():
    with pytest.raises(ValueError):
        _hbond_graph("atom", hbond_types=["bb-xx"])


def test_add_hydrogen_bond_interactions_single_type_string():
    """A single type can be passed as a string rather than a list."""
    edges = [
        set(
            get_edges_by_bond_type(
                _hbond_graph("atom", hbond_types=t), "hbond"
            )
        )
        for t in ("bb-bb", ["bb-bb"])
    ]
    assert edges[0] and edges[0] == edges[1]


def test_add_hydrogen_bond_interactions_partial_alt_loc():
    """Atoms of a residue whose CA has an alt_loc are still used.

    Residue node IDs include the CA's alt_loc (``A:LEU:5:A``) but the
    residue's other atoms may have none, so matching atoms to nodes by node ID
    dropped them.
    """
    o, n = _helical_backbone_hbond(_hbond_graph("atom"))
    chain, _, res_num, _ = o.split(":")

    df = read_pdb_to_dataframe(DATA_PATH)
    ca = (
        (df["chain_id"] == chain)
        & (df["residue_number"] == int(res_num))
        & (df["atom_name"] == "CA")
    )
    df.loc[ca, "alt_loc"] = "A"

    g = _hbond_graph("CA", df=df)
    o_node, n_node = f"{_residue(o)}:A", _residue(n)
    assert o_node in g
    assert g.has_edge(o_node, n_node)
    assert "hbond" in g.edges[o_node, n_node]["kind"]


def test_add_hydrogen_bond_interactions_removed_insertions():
    """With ``insertions=False``, removed inserted residues add no hbonds.

    Moves the ``O(i)`` residue of a helical hbond to insertion ``rA`` of a
    distant residue ``r`` (renamed to match ``r``, numbered after it). ``rA``
    is removed from the graph but shared ``r``'s node ID, so its hbond was
    given to ``r``.
    """
    o, n = _helical_backbone_hbond(_hbond_graph("atom"))
    chain, _, res_num, _ = o.split(":")
    n_coords = _hbond_graph("atom").nodes[n]["coords"]

    df = read_pdb_to_dataframe(DATA_PATH)
    ca = df.loc[(df["chain_id"] == chain) & (df["atom_name"] == "CA")]
    dist = np.linalg.norm(
        ca[["x_coord", "y_coord", "z_coord"]].to_numpy() - n_coords, axis=1
    )
    r = ca[dist > 15].iloc[0]
    r_atoms = (df["chain_id"] == chain) & (
        df["residue_number"] == r["residue_number"]
    )
    mask = (df["chain_id"] == chain) & (df["residue_number"] == int(res_num))
    # Inserted residues follow their parent in the file
    df.loc[mask, "atom_number"] = df.loc[r_atoms, "atom_number"].max() + 1
    df.loc[mask, "residue_number"] = r["residue_number"]
    df.loc[mask, "residue_name"] = r["residue_name"]
    df.loc[mask, "insertion"] = "A"

    g = _hbond_graph("CA", df=df, config_kwargs={"insertions": False})
    r_node = f"{chain}:{r['residue_name']}:{r['residue_number']}"
    n_node = _residue(n)
    assert r_node in g and n_node in g
    assert not g.has_edge(r_node, n_node)


def test_add_hydrogen_bond_interactions_side_chain_to_next_residue():
    """Side chain hbonds to the next residue's backbone N are kept.

    Asp OD1 47 and N 48 of chain A are 3.2A apart (an Asx motif).
    """
    g = _hbond_graph("atom")
    assert g.has_edge("A:ASP:47:OD1", "A:LEU:48:N")


@pytest.mark.parametrize(
    "res_name,variant",
    [("SER", "SEP"), ("THR", "TPO"), ("TYR", "PTR"), ("TYR", "TPQ")],
)
def test_add_hydrogen_bond_interactions_modified_side_chains(
    res_name, variant
):
    """Modified side chains don't donate as their parent residue would.

    Phosphorylated SEP, TPO and PTR have no hydroxyl hydrogen, and TPQ's
    parent is PHE, which has no side chain donors or acceptors.
    """
    g = _hbond_graph("atom", hbond_types=["sc-sc"])
    edge = next(
        (
            (u, v)
            for x, y in get_edges_by_bond_type(g, "hbond")
            for u, v in ((x, y), (y, x))
            if g.nodes[u]["residue_name"] == res_name
            and not _is_donor(g.nodes[v])
        ),
        None,
    )
    if edge is None:
        pytest.skip(f"No {res_name} donor side chain hbond in 4hhb")
    u, v = edge
    chain, _, res_num = _residue(u).split(":")[:3]

    df = read_pdb_to_dataframe(DATA_PATH)
    mask = (df["chain_id"] == chain) & (df["residue_number"] == int(res_num))
    df.loc[mask, "residue_name"] = variant

    g = _hbond_graph("atom", df=df, hbond_types=["sc-sc"])
    u_new = u.replace(f":{res_name}:", f":{variant}:", 1)
    assert u_new in g
    assert not g.has_edge(u_new, v)


def test_add_hydrogen_bond_interactions_no_backbone_warns(monkeypatch):
    """Asking for backbone hbonds without backbone atoms logs a warning."""
    g = _hbond_graph("CA", hbond_types=["sc-sc"])
    log = MagicMock()
    monkeypatch.setattr(distance, "log", log)
    add_hydrogen_bond_interactions(g, rgroup_df=g.graph["rgroup_df"])
    assert "backbone" in log.warning.call_args.args[0]


def test_add_hydrogen_bond_interactions_no_matching_atoms_warns(monkeypatch):
    """A dataframe whose atoms match no graph node logs a warning."""
    g = _hbond_graph("CA")
    df = g.graph["raw_pdb_df"].assign(chain_id="Z")
    log = MagicMock()
    monkeypatch.setattr(distance, "log", log)
    add_hydrogen_bond_interactions(g, rgroup_df=df)
    assert "No atoms" in log.warning.call_args.args[0]


def test_add_hydrogen_bond_interactions_empty_types():
    with pytest.raises(ValueError):
        _hbond_graph("atom", hbond_types=[])


@pytest.mark.parametrize(
    "granularity,columns",
    [("CA", ["insertion", "occupancy"]), ("atom", ["alt_loc"])],
)
def test_add_hydrogen_bond_interactions_missing_columns(granularity, columns):
    """Dataframes without insertion / alt_loc columns are treated as blank."""
    g = _hbond_graph(granularity)
    expected = set(get_edges_by_bond_type(g, "hbond"))
    g.remove_edges_from(list(g.edges()))
    add_hydrogen_bond_interactions(
        g, rgroup_df=g.graph["raw_pdb_df"].drop(columns=columns)
    )
    assert set(get_edges_by_bond_type(g, "hbond")) == expected


@pytest.mark.parametrize("variant", ["HSD", "HSE", "HSP", "ASH", "GLH", "LYN"])
def test_add_hydrogen_bond_interactions_md_residue_names(variant):
    """Backbone hbonds of residues with MD (CHARMM/Amber) names are found."""
    o, n = _helical_backbone_hbond(_hbond_graph("atom"))
    chain, res_name, res_num, _ = n.split(":")

    df = read_pdb_to_dataframe(DATA_PATH)
    mask = (df["chain_id"] == chain) & (df["residue_number"] == int(res_num))
    df.loc[mask, "residue_name"] = variant

    g = _hbond_graph("atom", df=df)
    n_new = f"{chain}:{variant}:{res_num}:N"
    assert n_new in g
    assert g.has_edge(o, n_new)


@pytest.mark.parametrize(
    "res_name,variant",
    [
        ("SER", "DSN"),
        ("THR", "DTH"),
        ("HIS", "HIE"),
        ("HIS", "HSD"),
        ("ASP", "ASH"),
        ("ASP", "DAS"),
        ("GLU", "GLH"),
        ("LYS", "LYN"),
    ],
)
def test_add_hydrogen_bond_interactions_residue_variants(res_name, variant):
    """Side chain donors/acceptors of residue variants are used."""
    g = _hbond_graph("atom", hbond_types=["sc-sc"])
    edge = next(
        (
            (u, v)
            for u, v in get_edges_by_bond_type(g, "hbond")
            if g.nodes[u]["residue_name"] == res_name
        ),
        None,
    )
    if edge is None:
        pytest.skip(f"No {res_name} side chain hbond in 4hhb")
    u, v = edge
    chain, _, res_num = _residue(u).split(":")[:3]

    df = read_pdb_to_dataframe(DATA_PATH)
    mask = (df["chain_id"] == chain) & (df["residue_number"] == int(res_num))
    df.loc[mask, "residue_name"] = variant

    g = _hbond_graph("atom", df=df, hbond_types=["sc-sc"])
    u_new = u.replace(f":{res_name}:", f":{variant}:", 1)
    assert u_new in g
    assert g.has_edge(u_new, v)


def _helical_backbone_hbond(g: nx.Graph) -> tuple[str, str]:
    """An ``O(i)``-``N(i+4)`` hbond edge in chain A as ``(O node, N node)``."""
    for u, v in get_edges_by_bond_type(g, "hbond"):
        if g.nodes[u]["atom_type"] == "N":
            u, v = v, u
        o, n = g.nodes[u], g.nodes[v]
        if (
            o["atom_type"] == "O"
            and n["atom_type"] == "N"
            and o["chain_id"] == n["chain_id"] == "A"
            and n["residue_number"] - o["residue_number"] == 4
        ):
            return u, v
    raise AssertionError("No O(i)-N(i+4) hydrogen bond found in chain A")


def test_add_hydrogen_bond_interactions_insertion_codes():
    """Residues numbered ``i, iA, iB, ...`` are not treated as adjacent.

    Renumbers residues ``i..i+4`` of a helical ``O(i)``-``N(i+4)`` hbond to
    ``i, iA, iB, iC, iD``; the hbond must still be found.
    """
    o, n = _helical_backbone_hbond(_hbond_graph("atom"))
    start = int(o.split(":")[2])

    df = read_pdb_to_dataframe(DATA_PATH)
    for offset, insertion in enumerate(["", "A", "B", "C", "D"]):
        mask = (df["chain_id"] == "A") & (
            df["residue_number"] == start + offset
        )
        df.loc[mask, "residue_number"] = start
        df.loc[mask, "insertion"] = insertion

    g = _hbond_graph("atom", df=df)
    # Residue i keeps its number and has no insertion code, so ``o`` is
    # unchanged.
    n_new = n.replace(f":{start + 4}:", f":{start}:D:")
    assert o in g
    assert n_new in g
    assert g.has_edge(o, n_new)
    assert "hbond" in g.edges[o, n_new]["kind"]


def test_add_hydrogen_bond_interactions_same_number_hetatm():
    """A kept water numbered like a protein residue gets none of its atoms.

    Moves a water to the number of the ``O(i)`` residue of a helical hbond.
    Atoms were matched to nodes without the residue name, so the residue's
    ``O`` was also assigned to the water's ``O`` node.
    """
    o, n = _helical_backbone_hbond(_hbond_graph("atom"))
    chain, _, res_num, _ = o.split(":")

    df = read_pdb_to_dataframe(DATA_PATH)
    water = df.index[(df["chain_id"] == chain) & (df["residue_name"] == "HOH")]
    df.loc[water[0], "residue_number"] = int(res_num)

    # alt_locs="include": otherwise graph construction keeps only one of
    # the two O atoms with the same chain and residue number.
    g = _hbond_graph(
        "atom",
        df=df,
        config_kwargs={"keep_hets": ["HOH"], "alt_locs": "include"},
    )
    water_node = f"{chain}:HOH:{res_num}:O"
    assert water_node in g
    assert g.has_edge(o, n)
    # Waters are not hydrogen bond donors or acceptors here
    assert not any(
        "hbond" in g.edges[water_node, nbr]["kind"]
        for nbr in g.neighbors(water_node)
    )


@pytest.mark.parametrize(
    "variant", ["HYP", "DPR", "3HP", "4HP", "SAR", "MLE", "MVA", "BMT"]
)
def test_add_hydrogen_bond_interactions_proline_variants(variant):
    """Backbone N without an amide hydrogen is not a hydrogen bond donor.

    Covers proline variants (including hydroxyprolines 3HP / 4HP, which
    RESI_THREE_TO_1 maps to X) and N-methylated residues.
    """
    _, n = _helical_backbone_hbond(_hbond_graph("atom"))
    chain, res_name, res_num, _ = n.split(":")

    df = read_pdb_to_dataframe(DATA_PATH)
    mask = (df["chain_id"] == chain) & (df["residue_number"] == int(res_num))
    df.loc[mask, "residue_name"] = variant

    g = _hbond_graph("atom", df=df)
    n_new = f"{chain}:{variant}:{res_num}:N"
    assert n_new in g
    assert not any(
        "hbond" in g.edges[n_new, nbr]["kind"] for nbr in g.neighbors(n_new)
    )


def test_add_aromatic_interactions(net):
    """
    Tests the function add_aromatic_interactions_.
    The test checks that each residue in an aromatic interaction
    is one of the aromatic residues.
    """
    resis = get_edges_by_bond_type(net, "aromatic")
    for n1, n2 in resis:
        assert net.nodes[n1]["residue_name"] in AROMATIC_RESIS
        assert net.nodes[n2]["residue_name"] in AROMATIC_RESIS


def test_add_aromatic_sulphur_interactions():
    """Tests the function add_aromatic_sulphur_interactions_."""
    config = ProteinGraphConfig(
        edge_construction_functions=[add_aromatic_sulphur_interactions]
    )
    net = construct_graph(config=config, path=str(DATA_PATH))
    resis = get_edges_by_bond_type(net, "aromatic_sulphur")
    assert resis
    for n1, n2 in resis:
        condition1 = (
            net.nodes[n1]["residue_name"] in SULPHUR_RESIS
            and net.nodes[n2]["residue_name"] in AROMATIC_RESIS
        )

        condition2 = (
            net.nodes[n2]["residue_name"] in SULPHUR_RESIS
            and net.nodes[n1]["residue_name"] in AROMATIC_RESIS
        )

        assert condition1 or condition2


def test_add_ionic_interactions(net):
    """
    Tests the function add_ionic_interactions_.
    This test checks that residues involved in ionic interactions
    are indeed oppositely-charged.
    Another test is needed to make sure that ionic interactions
    are not missed.
    """
    resis = get_edges_by_bond_type(net, "ionic")
    for n1, n2 in resis:
        resi1 = net.nodes[n1]["residue_name"]
        resi2 = net.nodes[n2]["residue_name"]

        condition1 = resi1 in POS_AA and resi2 in NEG_AA
        condition2 = resi2 in POS_AA and resi1 in NEG_AA

        assert condition1 or condition2


@pytest.mark.skip(reason="Not yet implemented.")
def test_get_ring_centroids(pdb_df):
    """Test the function get_ring_centroids."""
    print(pdb_df)
    ring_atom_TYR = get_ring_atoms(pdb_df, "TYR")
    assert len(ring_atom_TYR) == 32
    centroid_TYR = get_ring_centroids(ring_atom_TYR)
    assert len(centroid_TYR) == 16

    ring_atom_PHE = get_ring_atoms(pdb_df, "PHE")
    assert len(ring_atom_PHE) == 36
    centroid_PHE = get_ring_centroids(ring_atom_PHE)
    assert len(centroid_PHE) == 18


def test_add_cation_pi_interactions():
    """Tests the function add_cation_pi_interactions."""
    config = ProteinGraphConfig(
        edge_construction_functions=[add_cation_pi_interactions]
    )
    net = construct_graph(config=config, path=str(DATA_PATH))
    resis = get_edges_by_bond_type(net, "cation_pi")
    assert resis
    for n1, n2 in resis:
        resi1 = net.nodes[n1]["residue_name"]
        resi2 = net.nodes[n2]["residue_name"]

        condition1 = resi1 in CATION_RESIS and resi2 in PI_RESIS
        condition2 = resi2 in CATION_RESIS and resi1 in PI_RESIS

        assert condition1 or condition2


def test_add_peptide_bonds():
    file_path = Path(__file__).parent.parent / "test_data/4hhb.pdb"
    # Peptide bonds are default
    G = construct_graph(path=str(file_path))

    for u, v in G.edges():
        assert abs(int(u.split(":")[2]) - int(v.split(":")[2])) == 1


def test_add_sequence_distance_edges():
    D = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    file_path = Path(__file__).parent.parent / "test_data/4hhb.pdb"

    for d in D:
        config = ProteinGraphConfig(
            edge_construction_functions=[
                partial(add_sequence_distance_edges, d=d)
            ]
        )
        G = construct_graph(path=str(file_path), config=config)
        for u, v in G.edges():
            assert abs(int(u.split(":")[2]) - int(v.split(":")[2])) == d


def test_salt_bridge_interactions():
    """
    Test to ensure salt bridges are only between anionic and cationic residues.
    Also checks distances are correct on atom graphs.
    """
    g = construct_graph(
        pdb_code="216L",
        config=ProteinGraphConfig(
            edge_construction_functions=[add_salt_bridges]
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "salt_bridge" in d["kind"]
        res1 = g.nodes[u]["residue_name"]
        res2 = g.nodes[v]["residue_name"]

        assert (
            res1 in SALT_BRIDGE_CATIONS and res2 in SALT_BRIDGE_ANIONS
        ) or (res1 in SALT_BRIDGE_ANIONS and res2 in SALT_BRIDGE_CATIONS), (
            "Salt bridge not between cations and anions"
        )

    # Test distances on atom graphs
    g = construct_graph(
        pdb_code="216L",
        config=ProteinGraphConfig(
            edge_construction_functions=[add_salt_bridges], granularity="atom"
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "salt_bridge" in d["kind"]
        res1 = g.nodes[u]["residue_name"]
        res2 = g.nodes[v]["residue_name"]

        assert (
            res1 in SALT_BRIDGE_CATIONS and res2 in SALT_BRIDGE_ANIONS
        ) or (res1 in SALT_BRIDGE_ANIONS and res2 in SALT_BRIDGE_CATIONS), (
            "Salt bridge not between cations and anions"
        )
        assert d["distance"] < 4.0, "Salt bridge distance is too long"


def test_vdw_interactions():
    """
    Test to ensure vdw interactions are identified and are of correct length in
    atomic graphs.
    """
    g = construct_graph(
        pdb_code="216L",
        config=ProteinGraphConfig(
            edge_construction_functions=[add_vdw_interactions]
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "vdw" in d["kind"], "Edge not vdw"

    # Test distances on atom graphs
    g = construct_graph(
        pdb_code="216L",
        config=ProteinGraphConfig(
            edge_construction_functions=[add_vdw_interactions],
            granularity="atom",
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "vdw" in d["kind"]
        res1 = g.nodes[u]["element_symbol"]
        res2 = g.nodes[v]["element_symbol"]
        rad1 = VDW_RADII[res1]
        rad2 = VDW_RADII[res2]

        assert res1 != "H" and res2 != "H", "Hydrogen in vdw interaction"
        assert d["distance"] < 0.5 + rad1 + rad2, (
            f"Vdw distance is too long: {d['distance']}"
        )


def test_vdw_clashes():
    """
    Test to ensure vdw clashes are identified and are of correct length in
    atomic graphs.
    """
    g = construct_graph(
        pdb_code="216L",
        config=ProteinGraphConfig(
            edge_construction_functions=[add_vdw_clashes]
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "vdw_clash" in d["kind"], "Edge not vdw_clash"

    # Test distances on atom graphs
    g = gp.construct_graph(
        pdb_code="216L",
        config=gp.ProteinGraphConfig(
            edge_construction_functions=[add_vdw_clashes],
            granularity="atom",
        ),
    )
    for u, v, d in g.edges(data=True):
        assert "vdw_clash" in d["kind"]
        res1 = g.nodes[u]["element_symbol"]
        res2 = g.nodes[v]["element_symbol"]
        rad1 = VDW_RADII[res1]
        rad2 = VDW_RADII[res2]

        assert res1 != "H" and res2 != "H", "Hydrogen in vdw clash interaction"
        assert d["distance"] < rad1 + rad2, (
            f"Vdw clash distance is too long: {d['distance']}"
        )


def test_filter_distmat():
    pdb_df = pd.DataFrame(
        {
            "node_id": ["A:HIS:1", "A:TYR:2", "B:ALA:3"],
            "chain_id": ["A", "A", "B"],
        }
    )

    distmat = pd.DataFrame([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0], [2.0, 2.0, 0.0]])

    exclude_edges_vals = [["intra"], ["inter"]]
    expected_distmats = [
        pd.DataFrame(
            [
                [0.0, INFINITE_DIST, 2.0],
                [INFINITE_DIST, 0.0, 2.0],
                [2.0, 2.0, 0.0],
            ]
        ),
        pd.DataFrame(
            [
                [0.0, 1.0, INFINITE_DIST],
                [1.0, 0.0, INFINITE_DIST],
                [INFINITE_DIST, INFINITE_DIST, 0.0],
            ]
        ),
    ]

    for vals, distmat_expected in zip(exclude_edges_vals, expected_distmats):
        distmat_out = filter_distmat(pdb_df, distmat, vals, False)
        pd.testing.assert_frame_equal(distmat_expected, distmat_out)


def test_add_k_nn_edges():
    pdb_df = pd.DataFrame(
        {
            "residue_number": [1, 2, 3, 4],
            "node_id": ["A:HIS:1", "A:TYR:2", "B:ALA:3", "B:ALA:4"],
            "chain_id": ["A", "A", "B", "B"],
            "x_coord": [1.0, 2.0, 4.0, 8.0],
            "y_coord": [0.0, 0.0, 0.0, 0.0],
            "z_coord": [0.0, 0.0, 0.0, 0.0],
        }
    )
    g_empty = nx.empty_graph(pdb_df["node_id"])
    g_empty.graph["pdb_df"] = pdb_df
    args_edges_pairs = [
        (
            {"k": 1},
            [
                ("A:HIS:1", "A:TYR:2"),
                ("A:TYR:2", "B:ALA:3"),
                ("B:ALA:3", "B:ALA:4"),
            ],
        ),
        (
            {"k": 2},
            [
                ("A:HIS:1", "A:TYR:2"),
                ("A:HIS:1", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:4"),
                ("B:ALA:3", "B:ALA:4"),
            ],
        ),
        (
            {"k": 1, "exclude_edges": ["intra"]},
            [
                ("A:HIS:1", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:4"),
            ],
        ),
        (
            {"k": 1, "exclude_edges": ["inter"]},
            [
                ("A:HIS:1", "A:TYR:2"),
                ("B:ALA:3", "B:ALA:4"),
            ],
        ),
        (
            {"k": 2, "exclude_edges": ["intra"], "exclude_self_loops": False},
            [
                ("A:HIS:1", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:3"),
                ("A:TYR:2", "B:ALA:4"),
                ("A:HIS:1", "A:HIS:1"),
                ("A:TYR:2", "A:TYR:2"),
                ("B:ALA:3", "B:ALA:3"),
                ("B:ALA:4", "B:ALA:4"),
            ],
        ),
        (
            {"k": 1, "exclude_edges": ["intra"], "exclude_self_loops": False},
            [
                ("A:HIS:1", "A:HIS:1"),
                ("A:TYR:2", "A:TYR:2"),
                ("B:ALA:3", "B:ALA:3"),
                ("B:ALA:4", "B:ALA:4"),
            ],
        ),
    ]

    for args, edges_expected in args_edges_pairs:
        g = copy.deepcopy(g_empty)
        add_k_nn_edges(g, **args)
        edges_real = list(g.edges())
        assert set(edges_real) == set(edges_expected)


def test_insertion_codes_in_add_k_nn_edges():
    pdb_df = pd.DataFrame(
        {
            "residue_number": [1, 2, 3],
            "node_id": ["A:HIS:1", "A:TYR:2", "B:ALA:4:altB"],
            "chain_id": ["A", "A", "B"],
            "x_coord": [1.0, 2.0, 3.0],
            "y_coord": [4.0, 5.0, 6.0],
            "z_coord": [7.0, 8.0, 9.0],
        },
        index=[0, 1, 3],  # simulating dropped "B:ALA:4:altA"
    )
    g = nx.empty_graph(pdb_df["node_id"])
    g.graph["pdb_df"] = pdb_df
    add_k_nn_edges(g, k=3)

    edges_expected = [
        ("A:HIS:1", "A:TYR:2"),
        ("A:HIS:1", "B:ALA:4:altB"),
        ("A:TYR:2", "B:ALA:4:altB"),
    ]

    assert set(g.edges()) == set(edges_expected)


@pytest.mark.parametrize("peptide_fn", [add_peptide_bonds, peptide_bonds])
def test_peptide_bonds_keep_existing_edge_kinds(peptide_fn):
    """Adding peptide bonds must not overwrite kinds of existing edges."""
    knn = partial(add_k_nn_edges, k=3)
    kinds = []
    for funcs in ([knn, peptide_fn], [peptide_fn, knn]):
        config = ProteinGraphConfig(edge_construction_functions=funcs)
        g = construct_graph(config=config, path=str(DATA_PATH))
        kinds.append(
            {frozenset((u, v)): d["kind"] for u, v, d in g.edges(data=True)}
        )
    assert kinds[0] == kinds[1]
    assert any({"knn", "peptide_bond"} <= k for k in kinds[0].values())


def test_add_k_nn_edges_between_residues_with_insertion_codes():
    """Residues that share a residue number but differ in insertion code
    (e.g. 52 and 52A) are distinct residues and should be connectable by kNN
    edges."""
    file_path = (
        Path(__file__).parent.parent / "test_data" / "input_pdb_cryst1.pdb"
    )
    config = ProteinGraphConfig(
        edge_construction_functions=[partial(add_k_nn_edges, k=5)]
    )
    G = construct_graph(path=str(file_path), config=config)

    for u, v in [
        ("H:TRP:52", "H:TYR:52:A"),
        ("H:ASP:100", "H:TYR:100:A"),
        ("H:TYR:100:A", "H:VAL:100:B"),
    ]:
        assert u in G and v in G
        assert G.has_edge(u, v), f"Missing kNN edge between {u} and {v}"


INSERTION_PDB = (
    Path(__file__).parent.parent / "test_data" / "input_pdb_cryst1.pdb"
)


@pytest.mark.parametrize(
    "edge_fn",
    [add_peptide_bonds, peptide_bonds],
    ids=["add", "intramolecular"],
)
def test_peptide_bonds_across_insertion_codes(edge_fn):
    """Residues differing only by insertion code are bonded in sequence."""
    config = ProteinGraphConfig(edge_construction_functions=[edge_fn])
    G = construct_graph(path=str(INSERTION_PDB), config=config)
    for u, v in [
        ("H:TRP:52", "H:TYR:52:A"),
        ("H:TYR:52:A", "H:ASP:53"),
        ("H:TYR:100:A", "H:VAL:100:B"),
    ]:
        assert G.has_edge(u, v), f"Missing peptide bond between {u} and {v}"


def test_sequence_distance_edges_across_insertion_codes():
    """52 and 53 are two apart when 52A is between them."""
    config = ProteinGraphConfig(
        edge_construction_functions=[partial(add_sequence_distance_edges, d=2)]
    )
    G = construct_graph(path=str(INSERTION_PDB), config=config)
    assert G.has_edge("H:TRP:52", "H:ASP:53")


# kNN keeps separations > long_interaction_threshold; the distance functions
# keep separations >= it. So a separation of 1 is excluded at 1 / 2 and
# included at 0 / 1 respectively.
@pytest.mark.parametrize(
    "edge_fn,excluded_at,included_at",
    [
        (partial(add_k_nn_edges, k=5), 1, 0),
        (partial(add_distance_threshold, threshold=5.0), 2, 1),
        (partial(add_distance_window, min=1.0, max=5.0), 2, 1),
    ],
)
def test_insertion_codes_one_residue_apart(edge_fn, excluded_at, included_at):
    """Residues differing only by insertion code (52 and 52A) are one
    position apart in sequence, like 52 and 53."""
    for threshold, connected in [(excluded_at, False), (included_at, True)]:
        fn = partial(edge_fn, long_interaction_threshold=threshold)
        config = ProteinGraphConfig(edge_construction_functions=[fn])
        G = construct_graph(path=str(INSERTION_PDB), config=config)
        assert G.has_edge("H:TRP:52", "H:TYR:52:A") is connected


# Interaction functions with an edge to perturb in each structure (4hhb has
# no disulfides).
INTERACTION_FUNCTIONS = [
    (distance.add_hydrophobic_interactions, DATA_PATH),
    (distance.add_disulfide_interactions, INSERTION_PDB),
    (distance.add_hydrogen_bond_interactions, DATA_PATH),
    (distance.add_ionic_interactions, DATA_PATH),
    (distance.add_aromatic_interactions, DATA_PATH),
    (distance.add_aromatic_sulphur_interactions, DATA_PATH),
    (distance.add_cation_pi_interactions, DATA_PATH),
    (distance.add_vdw_interactions, DATA_PATH),
    (distance.add_backbone_carbonyl_carbonyl_interactions, DATA_PATH),
    (distance.add_salt_bridges, DATA_PATH),
]
INTERACTION_IDS = [f.__name__ for f, _ in INTERACTION_FUNCTIONS]


def _interaction_graph(func, df: pd.DataFrame, **config_kwargs) -> nx.Graph:
    config = ProteinGraphConfig(
        granularity="CA", edge_construction_functions=[func], **config_kwargs
    )
    return construct_graph(config=config, df=df, name="test")


def _residue_atoms(df: pd.DataFrame, node_id: str) -> pd.Series:
    """Rows of ``df`` in the residue of a residue node ID."""
    chain, _, res_num, *insertion = node_id.split(":")
    return (
        (df["chain_id"] == chain)
        & (df["residue_number"] == int(res_num))
        & (df["insertion"].fillna("") == (insertion[0] if insertion else ""))
    )


def _interaction_edge(func, path) -> tuple[pd.DataFrame, nx.Graph, str, str]:
    df = read_pdb_to_dataframe(path)
    g = _interaction_graph(func, df)
    u, v = sorted(g.edges())[0]
    return df, g, u, v


@pytest.mark.parametrize(
    "func,path", INTERACTION_FUNCTIONS, ids=INTERACTION_IDS
)
def test_interactions_partial_alt_loc(func, path):
    """Atoms of a residue whose CA alone has an alt_loc are used.

    The residue's node ID carries the CA's alt_loc (``A:LYS:16:A``) but its
    other atoms have none, so matching atoms to nodes by node ID dropped them.
    """
    df, _, u, v = _interaction_edge(func, path)
    df.loc[_residue_atoms(df, u) & (df["atom_name"] == "CA"), "alt_loc"] = "A"

    g = _interaction_graph(func, df)
    assert g.has_edge(f"{u}:A", v)


@pytest.mark.parametrize(
    "func,path", INTERACTION_FUNCTIONS, ids=INTERACTION_IDS
)
def test_interactions_alt_loc_conformers(func, path):
    """Each conformer's atoms are assigned to its own alt-loc node.

    Residue ``u`` is split into conformer A (unchanged) and conformer B, a
    copy 100A away listed first in the file. ``u:A`` keeps exactly ``u``'s
    edges and ``u:B`` gets none.
    """
    df, g, u, _ = _interaction_edge(func, path)
    atoms = _residue_atoms(df, u)
    copied = df.loc[atoms].assign(alt_loc="B", occupancy=0.5)
    copied["x_coord"] += 100
    df.loc[atoms, ["alt_loc", "occupancy"]] = ["A", 0.5]
    df = pd.concat([copied, df], ignore_index=True)

    g_alt = _interaction_graph(func, df, alt_locs="include")
    assert set(g_alt[f"{u}:A"]) == set(g[u])
    assert g_alt.degree(f"{u}:B") == 0


@pytest.mark.parametrize(
    "func,path", INTERACTION_FUNCTIONS, ids=INTERACTION_IDS
)
def test_interactions_no_edge_between_conformers(func, path):
    """A residue's conformer nodes don't interact with each other.

    Only ``u``'s CA gets a conformer B (0.3A away), so with
    ``alt_locs="include"`` its other atoms belong to both ``u:A`` and
    ``u:B``, 0A apart.
    """
    df, _, u, _ = _interaction_edge(func, path)
    ca = _residue_atoms(df, u) & (df["atom_name"] == "CA")
    copied = df.loc[ca].assign(alt_loc="B", occupancy=0.5)
    copied["x_coord"] += 0.3
    df.loc[ca, ["alt_loc", "occupancy"]] = ["A", 0.5]
    df = pd.concat([df, copied], ignore_index=True)

    g_alt = _interaction_graph(func, df, alt_locs="include")
    assert {f"{u}:A", f"{u}:B"} <= set(g_alt)
    assert not g_alt.has_edge(f"{u}:A", f"{u}:B")


@pytest.mark.parametrize(
    "func,along_normal",
    [
        (distance.add_aromatic_interactions, False),
        (distance.add_pi_stacking_interactions, True),
    ],
    ids=["aromatic", "pi_stacking"],
)
def test_ring_interactions_no_edge_between_conformers(func, along_normal):
    """A residue's ring conformers don't interact with each other.

    The CA and ring of a PHE get a conformer B 5A away (along the ring normal
    for pi-stacking), which the ring functions would otherwise pair up.
    """
    df = read_pdb_to_dataframe(DATA_PATH)
    phe = df.loc[(df["residue_name"] == "PHE") & (df["atom_name"] == "CA")]
    chain, res_num = phe.iloc[0][["chain_id", "residue_number"]]
    u = f"{chain}:PHE:{res_num}"
    ring = distance.get_ring_atoms(df, "PHE")
    ring = ring.loc[_residue_atoms(ring, u)]
    split = _residue_atoms(df, u) & df["atom_name"].isin(
        ["CA", *ring["atom_name"]]
    )
    shift = np.array([5.0, 0.0, 0.0])
    if along_normal:
        normal = distance.compute_ring_normal(ring)
        shift = 5.0 * normal / np.linalg.norm(normal)
    copied = df.loc[split].assign(alt_loc="B", occupancy=0.5)
    copied[["x_coord", "y_coord", "z_coord"]] += shift
    df.loc[split, ["alt_loc", "occupancy"]] = ["A", 0.5]
    df = pd.concat([df, copied], ignore_index=True)

    g_alt = _interaction_graph(func, df, alt_locs="include")
    assert {f"{u}:A", f"{u}:B"} <= set(g_alt)
    assert not g_alt.has_edge(f"{u}:A", f"{u}:B")


def test_interactions_rna_atom_graph():
    """On ``rna_atom`` graphs (one node per atom), atoms are matched to their
    own node, not to every atom node of their nucleotide."""
    from graphein.rna.config import RNAGraphConfig
    from graphein.rna.graphs import construct_graph as construct_rna_graph

    path = Path(__file__).parents[2] / "rna" / "test_data" / "2jyf.pdb"
    config = RNAGraphConfig(edge_construction_functions=[add_vdw_interactions])
    g = construct_rna_graph(config=config, path=str(path))
    assert g.graph["node_type"] == "rna_atom"
    assert g.number_of_edges() > 0
    for u, v in g.edges():
        radii = sum(VDW_RADII[g.nodes[n]["element_symbol"]] for n in (u, v))
        dist = np.linalg.norm(g.nodes[u]["coords"] - g.nodes[v]["coords"])
        assert dist <= radii + 0.5, (u, v, dist)


@pytest.mark.parametrize("granularity", ["CA", "atom"])
def test_vdw_remove_intraresidue_keeps_interresidue_edges(granularity):
    """Only edges within one residue are removed, not edges between
    residues of the same type (e.g. two LEUs on one chain)."""

    def build(remove_intraresidue):
        func = partial(
            add_vdw_interactions, remove_intraresidue=remove_intraresidue
        )
        config = ProteinGraphConfig(
            granularity=granularity, edge_construction_functions=[func]
        )
        return construct_graph(config=config, path=str(DATA_PATH))

    def residue(g, n):
        return g.nodes[n]["chain_id"], g.nodes[n]["residue_number"]

    g, g_all = build(True), build(False)
    inter = {
        frozenset(e)
        for e in g_all.edges()
        if residue(g_all, e[0]) != residue(g_all, e[1])
    }
    assert any(
        g_all.nodes[u]["residue_name"] == g_all.nodes[v]["residue_name"]
        for u, v in map(tuple, inter)
    )
    assert {frozenset(e) for e in g.edges()} == inter


@pytest.mark.parametrize(
    "func,path", INTERACTION_FUNCTIONS, ids=INTERACTION_IDS
)
def test_interactions_removed_insertions(func, path):
    """With ``insertions=False``, removed inserted residues add no edges.

    Moves residue ``u`` to insertion ``rA`` of a distant residue ``r`` of the
    same type. ``rA`` is removed from the graph but shared ``r``'s node ID, so
    its edges were given to ``r``.
    """
    df, g, u, v = _interaction_edge(func, path)
    res_name = g.nodes[u]["residue_name"]
    ca = df.loc[(df["atom_name"] == "CA") & (df["insertion"] == "")]
    coords = ["x_coord", "y_coord", "z_coord"]
    dist = np.min(
        [
            np.linalg.norm(
                ca[coords].to_numpy() - g.nodes[n]["coords"], axis=1
            )
            for n in (u, v)
        ],
        axis=0,
    )
    r = ca.loc[(ca["residue_name"] == res_name) & (dist > 30)].iloc[0]
    r_atoms = (df["chain_id"] == r["chain_id"]) & (
        df["residue_number"] == r["residue_number"]
    )
    atoms = _residue_atoms(df, u)
    # Inserted residues follow their parent in the file
    df.loc[atoms, "atom_number"] = df.loc[r_atoms, "atom_number"].max() + 1
    df.loc[atoms, "chain_id"] = r["chain_id"]
    df.loc[atoms, "residue_number"] = r["residue_number"]
    df.loc[atoms, "insertion"] = "A"

    g = _interaction_graph(func, df, insertions=False)
    r_node = f"{r['chain_id']}:{res_name}:{r['residue_number']}"
    assert r_node in g and v in g
    assert not g.has_edge(r_node, v)


def test_assign_atoms_to_nodes_uses_node_conformer():
    """A residue's atoms come from the conformer of its node's CA.

    Ser CA alt_loc A has the higher occupancy, so the node is ``:A``. OG
    alt_loc B has the higher occupancy, but OG A is the atom of conformer A.
    """
    df = read_pdb_to_dataframe(DATA_PATH)
    ser = df.loc[df["residue_name"] == "SER"].iloc[0]
    residue = f"{ser['chain_id']}:SER:{ser['residue_number']}"
    node = f"{residue}:A"
    split = _residue_atoms(df, residue) & df["atom_name"].isin(["CA", "OG"])
    copied = df.loc[split].assign(alt_loc="B")
    copied["x_coord"] += 0.5
    df.loc[split, "alt_loc"] = "A"
    df = pd.concat([df, copied], ignore_index=True)
    atoms = _residue_atoms(df, residue)
    for atom, alt, occupancy in [
        ("CA", "A", 0.6),
        ("CA", "B", 0.4),
        ("OG", "A", 0.4),
        ("OG", "B", 0.6),
    ]:
        rows = atoms & (df["atom_name"] == atom) & (df["alt_loc"] == alt)
        df.loc[rows, "occupancy"] = occupancy

    g = construct_graph(
        config=ProteinGraphConfig(granularity="CA"), df=df, name="test"
    )
    assert node in g
    assigned = distance.assign_atoms_to_nodes(g, g.graph["raw_pdb_df"])
    og = assigned.loc[
        (assigned["node_id"] == node) & (assigned["atom_name"] == "OG")
    ]
    assert og["alt_loc"].tolist() == ["A"]


def _split_conformers(
    df: pd.DataFrame, rows: pd.Series, shift: float, occupancy: float = 0.6
) -> pd.DataFrame:
    """Give ``rows`` of ``df`` a conformer B, ``shift`` A away in x, with
    occupancy ``1 - occupancy``. The original rows become conformer A."""
    copied = df.loc[rows].assign(alt_loc="B", occupancy=1 - occupancy)
    copied["x_coord"] += shift
    df = df.copy()
    df.loc[rows, ["alt_loc", "occupancy"]] = ["A", occupancy]
    return pd.concat([df, copied], ignore_index=True)


def test_assign_atoms_to_nodes_conformer_from_whole_residue():
    """A node without an alt_loc gets the conformer chosen from all of its
    residue's atoms, whichever atoms are passed in, so every edge function
    uses the same conformer.

    A LYS side chain is split into conformers A and B. A has the higher mean
    occupancy, but NZ alone favours B.
    """
    df = read_pdb_to_dataframe(DATA_PATH)
    lys = df.loc[df["residue_name"] == "LYS"].iloc[0]
    residue = f"{lys['chain_id']}:LYS:{lys['residue_number']}"
    side_chain = _residue_atoms(df, residue) & ~df["atom_name"].isin(
        ["N", "CA", "C", "O"]
    )
    df = _split_conformers(df, side_chain, 0.5, occupancy=0.7)
    nz = _residue_atoms(df, residue) & (df["atom_name"] == "NZ")
    df.loc[nz, "occupancy"] = np.where(df.loc[nz, "alt_loc"] == "A", 0.3, 0.7)

    g = construct_graph(
        config=ProteinGraphConfig(granularity="CA"), df=df, name="test"
    )
    assert residue in g
    assigned = distance.assign_atoms_to_nodes(g, df.loc[nz])
    assert assigned["alt_loc"].tolist() == ["A"]


def test_assign_atoms_to_nodes_one_ring_with_include():
    """With ``alt_locs="include"``, a node whose CA has no alt_loc gets one
    conformer of its ring (the higher occupancy), not both, which would put
    its ring centroid between the two rings."""
    df = read_pdb_to_dataframe(DATA_PATH)
    phe = df.loc[df["residue_name"] == "PHE"].iloc[0]
    residue = f"{phe['chain_id']}:PHE:{phe['residue_number']}"
    ring = _residue_atoms(df, residue) & df["atom_name"].isin(
        AA_RING_ATOMS["PHE"]
    )
    df = _split_conformers(df, ring, 100.0)

    g = construct_graph(
        config=ProteinGraphConfig(granularity="CA", alt_locs="include"),
        df=df,
        name="test",
    )
    assert residue in g
    assigned = distance.assign_atoms_to_nodes(
        g, distance.get_ring_atoms(df, "PHE")
    )
    assert set(assigned.loc[assigned["node_id"] == residue, "alt_loc"]) == {
        "A"
    }


@pytest.mark.parametrize("column", ["alt_loc", "insertion"])
def test_assign_atoms_to_nodes_missing_column(column):
    """Graphs whose dataframes lack ``alt_loc`` or ``insertion`` columns
    treat them as blank."""
    g = construct_graph(
        config=ProteinGraphConfig(granularity="CA"), path=str(DATA_PATH)
    )
    expected = distance.assign_atoms_to_nodes(g, g.graph["raw_pdb_df"])
    for key in ("pdb_df", "raw_pdb_df"):
        g.graph[key] = g.graph[key].drop(columns=column)
    assigned = distance.assign_atoms_to_nodes(g, g.graph["raw_pdb_df"])
    assert len(assigned) == len(expected)


@pytest.mark.parametrize(
    "func,residue",
    [
        (distance.add_aromatic_sulphur_interactions, "MET"),
        (distance.add_cation_pi_interactions, "LYS"),
    ],
    ids=["aromatic_sulphur", "cation_pi"],
)
def test_microheterogeneity_no_edge_between_conformers(func, residue):
    """Conformers that are different residues (e.g. MET in A, PHE in B)
    are still alternatives of one residue, so they don't interact."""
    df = read_pdb_to_dataframe(DATA_PATH)
    ca = df.loc[(df["residue_name"] == residue) & (df["atom_name"] == "CA")]
    chain, res_num = ca.iloc[0][["chain_id", "residue_number"]]
    rows = _residue_atoms(df, f"{chain}:{residue}:{res_num}")
    df = _split_conformers(df, rows, 1.0, occupancy=0.5)
    df.loc[df["alt_loc"] == "B", "residue_name"] = "PHE"

    g = _interaction_graph(func, df, alt_locs="include")
    u, v = f"{chain}:{residue}:{res_num}:A", f"{chain}:PHE:{res_num}:B"
    assert {u, v} <= set(g)
    assert not g.has_edge(u, v)


def test_get_interacting_atom_pairs_skips_non_finite():
    """Atoms with NaN coordinates have no pairs (as with a distance
    matrix) rather than raising, and indices stay positions in ``df``."""
    df = pd.DataFrame(
        {
            "x_coord": [0.0, np.nan, 1.0, 0.5],
            "y_coord": [0.0, 0.0, 0.0, np.inf],
            "z_coord": [0.0, 0.0, 0.0, 0.0],
        }
    )
    i, j = get_interacting_atom_pairs(2.0, df)
    assert list(zip(i, j)) == [(0, 2)]


@pytest.mark.parametrize(
    "func",
    [
        distance.add_hydrophobic_interactions,
        distance.add_vdw_interactions,
        partial(add_distance_threshold, long_interaction_threshold=0),
    ],
    ids=["hydrophobic", "vdw", "distance_threshold"],
)
def test_interactions_nan_coordinates(func):
    """A structure with a NaN coordinate still gets its other edges."""
    df = read_pdb_to_dataframe(DATA_PATH)
    expected = _interaction_graph(func, df)
    leu = df.loc[df["residue_name"] == "LEU"].iloc[0]
    rows = _residue_atoms(df, f"{leu['chain_id']}:LEU:{leu['residue_number']}")
    df.loc[rows & df["atom_name"].isin(["CA", "CB"]), "x_coord"] = np.nan
    g = _interaction_graph(func, df)
    assert g.number_of_edges() > 0
    assert set(g.edges()) <= set(expected.edges())


@pytest.mark.parametrize(
    "edge_fn",
    [
        partial(add_distance_threshold, threshold=5.0),
        partial(add_distance_window, min=0.0, max=5.0),
    ],
    ids=["threshold", "window"],
)
def test_distance_edges_no_self_loops(edge_fn):
    """A node is never within distance of itself, even with
    ``long_interaction_threshold=0``."""
    fn = partial(edge_fn, long_interaction_threshold=0)
    config = ProteinGraphConfig(edge_construction_functions=[fn])
    g = construct_graph(config=config, path=str(DATA_PATH))
    assert nx.number_of_selfloops(g) == 0


def test_hbond_peptide_check_uses_conformer_coordinates():
    """O(i)-N(i+1) is not an hbond when residue i has a distant conformer.

    The peptide bond check took the C of whichever copy came first, so a
    conformer B 100A away made the covalent O(i, A)-N(i+1) pair (~2.3A) look
    unbonded.
    """
    df = read_pdb_to_dataframe(DATA_PATH)
    g = _interaction_graph(add_hydrogen_bond_interactions, df)
    ca = df.loc[(df["atom_name"] == "CA") & (df["chain_id"] == "A")]
    for i, j in zip(ca.itertuples(), ca.iloc[1:].itertuples()):
        u = f"A:{i.residue_name}:{i.residue_number}"
        v = f"A:{j.residue_name}:{j.residue_number}"
        if not g.has_edge(u, v):
            break
    atoms = _residue_atoms(df, u)
    copied = df.loc[atoms].assign(alt_loc="B", occupancy=0.5)
    copied["x_coord"] += 100
    df.loc[atoms, ["alt_loc", "occupancy"]] = ["A", 0.5]
    df = pd.concat([copied, df], ignore_index=True)

    g = _interaction_graph(
        add_hydrogen_bond_interactions, df, alt_locs="include"
    )
    assert not g.has_edge(f"{u}:A", v)


def test_hbond_residue_variants_derived_from_parent_table():
    """The hbond residue variants are the parent-residue table's entries."""
    from graphein.protein.resi_atoms import NON_STANDARD_RESIS_PARENT

    assert distance.HBOND_RESIDUE_VARIANTS
    assert (
        distance.HBOND_RESIDUE_VARIANTS.items()
        <= NON_STANDARD_RESIS_PARENT.items()
    )
    for name in ("HSD", "HSE", "HSP", "HID", "HIE", "HIP", "ASH", "GLH"):
        assert name in NON_STANDARD_RESIS_PARENT
    assert NON_STANDARD_RESIS_PARENT["DTR"] == "TRP"
    for modified in ("SEP", "TPO", "PTR", "TYS", "STY"):
        assert modified not in distance.HBOND_RESIDUE_VARIANTS


@pytest.mark.parametrize("angstroms", [0.0, 2.2, 5.0])
def test_get_interacting_atom_pairs_matches_distance_matrix(angstroms):
    df = read_pdb_to_dataframe(
        path=str(Path(__file__).parent.parent / "test_data" / "4hhb.pdb")
    ).head(1000)
    rows, cols = get_interacting_atoms(angstroms, compute_distmat(df))
    expected = {(i, j) for i, j in zip(rows, cols) if i < j}

    i, j = get_interacting_atom_pairs(angstroms, df)
    assert set(zip(i, j)) == expected
    assert len(i) == len(expected)

    i, j = get_interacting_atom_pairs(angstroms, df.iloc[:0])
    assert len(i) == len(j) == 0


RING_STACKING_FUNCTIONS = [
    distance.add_pi_stacking_interactions,
    distance.add_t_stacking,
]


def _stacking_graph(df: pd.DataFrame, granularity: str = "CA") -> nx.Graph:
    config = ProteinGraphConfig(
        granularity=granularity,
        edge_construction_functions=RING_STACKING_FUNCTIONS,
    )
    return construct_graph(config=config, df=df, name="test")


def _stacked_phe(flip: bool) -> tuple[pd.DataFrame, str, str]:
    """4hhb with a copy of A:PHE:33 (as Z:PHE:1) stacked 3.8A along its ring
    normal. With ``flip``, the copy's CD1/CD2 and CE1/CE2 swap coordinates
    (the same ring), so its normal from the first three normal atoms in file
    order points the other way.
    """
    df = read_pdb_to_dataframe(DATA_PATH)
    u = "A:PHE:33"
    residue = df.loc[_residue_atoms(df, u)]
    ring = distance.get_ring_atoms(residue, "PHE")
    normal = distance.compute_ring_normal(ring)
    copied = residue.assign(chain_id="Z", residue_number=1)
    copied[["x_coord", "y_coord", "z_coord"]] += (
        3.8 * normal / np.linalg.norm(normal)
    )
    if flip:
        xyz = ["x_coord", "y_coord", "z_coord"]
        copied = copied.set_index("atom_name", drop=False)
        swapped = ["CD2", "CD1", "CE2", "CE1"]
        copied.loc[["CD1", "CD2", "CE1", "CE2"], xyz] = copied.loc[
            swapped, xyz
        ].to_numpy()
        copied = copied.reset_index(drop=True)
    return pd.concat([df, copied], ignore_index=True), u, "Z:PHE:1"


@pytest.mark.parametrize("flip", [False, True], ids=["same", "flipped"])
def test_pi_stacking_parallel_rings(flip):
    """Parallel stacked rings get a pi-stacking (and no T-stacking) edge,
    whichever way their ring normals point."""
    df, u, v = _stacked_phe(flip)
    g = _stacking_graph(df)
    assert g.edges[u, v]["kind"] == {"pi_stacking"}


@pytest.mark.parametrize("chain", ["A", "C"])
def test_t_stacking_4hhb(chain):
    """4hhb PHE33-PHE43 are T-shaped (#518): centroids 5.2A apart, normals
    75-77 degrees apart, one normal 29 degrees from the centroid vector."""
    df = read_pdb_to_dataframe(DATA_PATH)
    g = _interaction_graph(
        partial(distance.add_t_stacking, centroid_distance=7.0), df
    )
    u, v = f"{chain}:PHE:33", f"{chain}:PHE:43"
    assert g.edges[u, v]["kind"] == {"t_stacking"}


def test_t_stacking_centroid_distance_default():
    """The default centroid distance is GetContacts' 5.0A, which leaves out
    4hhb PHE33-PHE43 (5.2A)."""
    df = read_pdb_to_dataframe(DATA_PATH)
    g = _interaction_graph(distance.add_t_stacking, df)
    assert not g.has_edge("A:PHE:33", "A:PHE:43")


@pytest.mark.parametrize("atom", ["CE2", "CZ", "CD1"])
@pytest.mark.parametrize(
    "func", RING_STACKING_FUNCTIONS, ids=lambda f: f.__name__
)
def test_ring_stacking_truncated_ring(func, atom):
    """A ring missing any ring atom (truncated side chain) is skipped, not
    only one missing a normal atom (CE2): without CZ or CD1 its centroid
    would be off-centre."""
    df = read_pdb_to_dataframe(DATA_PATH)
    df = df.loc[~(_residue_atoms(df, "A:PHE:33") & (df["atom_name"] == atom))]
    # 7A, so that A:PHE:33 would have a T-stacking edge if it were kept
    g = _interaction_graph(partial(func, centroid_distance=7.0), df)
    assert all("A:PHE:33" not in e for e in g.edges())


@pytest.mark.parametrize("atom", ["CG", "CZ"])
@pytest.mark.parametrize(
    "func", RING_STACKING_FUNCTIONS, ids=lambda f: f.__name__
)
def test_ring_stacking_nan_coordinate(func, atom):
    """A ring with a NaN coordinate is skipped, whether or not the atom is
    one of those its normal is computed from (CG is, CZ isn't)."""
    df = read_pdb_to_dataframe(DATA_PATH)
    is_atom = _residue_atoms(df, "A:PHE:33") & (df["atom_name"] == atom)
    assert is_atom.sum() == 1
    df.loc[is_atom, "x_coord"] = np.nan
    # 7A, so that A:PHE:33 would have a T-stacking edge if it were kept
    g = _interaction_graph(partial(func, centroid_distance=7.0), df)
    assert all("A:PHE:33" not in e for e in g.edges())


def _between(g: nx.Graph, kind: str, u: str, v: str) -> set[frozenset]:
    """Edges of ``kind`` between the atoms of residues ``u`` and ``v``."""
    return {
        frozenset((a, b))
        for a, b in get_edges_by_bond_type(g, kind)
        if {a.rsplit(":", 1)[0], b.rsplit(":", 1)[0]} == {u, v}
    }


def test_ring_stacking_atom_graph():
    """On atom graphs, two stacked rings are joined by one edge between
    their representative atoms, as in GetContacts: the first by name of
    RING_NORMAL_ATOMS (CE1 for PHE and TYR, CD2 for TRP)."""
    df, u, v = _stacked_phe(flip=True)
    config = ProteinGraphConfig(
        granularity="atom",
        edge_construction_functions=[
            distance.add_pi_stacking_interactions,
            partial(distance.add_t_stacking, centroid_distance=7.0),
        ],
    )
    g = construct_graph(config=config, df=df, name="test")
    assert _between(g, "pi_stacking", u, v) == {
        frozenset((f"{u}:CE1", f"{v}:CE1"))
    }
    assert _between(g, "t_stacking", "A:PHE:33", "A:PHE:43") == {
        frozenset(("A:PHE:33:CE1", "A:PHE:43:CE1"))
    }
    stacked = {n for e in get_edges_by_bond_type(g, "t_stacking") for n in e}
    trp = {n for n in stacked if n.split(":")[1] == "TRP"}
    assert trp
    assert all(n.rsplit(":", 1)[1] == "CD2" for n in trp)


@pytest.mark.parametrize("atom", ["CZ", "CG", "CE1"])
def test_ring_stacking_atom_graph_partial_alt_loc(atom):
    """On atom graphs, a ring with an alt_loc on one atom is one ring: the
    atoms without an alt_loc join the chosen conformer's, and the pair gets
    one edge between representative atoms."""
    df, u, v = _stacked_phe(flip=False)
    split = _residue_atoms(df, v) & (df["atom_name"] == atom)
    copied = df.loc[split].assign(alt_loc="B", occupancy=0.4)
    copied["x_coord"] += 0.5
    df.loc[split, ["alt_loc", "occupancy"]] = ["A", 0.6]
    df = pd.concat([df, copied], ignore_index=True)

    g = _stacking_graph(df, granularity="atom")
    pi = get_edges_by_bond_type(g, "pi_stacking")
    between = [
        (a, b)
        for a, b in pi
        if {a.split(":")[0], b.split(":")[0]} == {"A", "Z"}
    ]
    assert len(between) == 1
    assert all(n.rsplit(":", 1)[1] == "CE1" for n in between[0])


def test_ring_stacking_coincident_rings_no_warning():
    """Rings with the same centroid (here a copy of A:PHE:33 as Z:PHE:1)
    give no divide-by-zero warnings."""
    df = read_pdb_to_dataframe(DATA_PATH)
    copied = df.loc[_residue_atoms(df, "A:PHE:33")].assign(
        chain_id="Z", residue_number=1
    )
    df = pd.concat([df, copied], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        g = _stacking_graph(df)
    assert not g.has_edge("A:PHE:33", "Z:PHE:1")


def test_aromatic_interactions_atom_graph():
    """On atom graphs, aromatic edges join every ring atom of one ring to
    every ring atom of the other, for the residue pairs of residue graphs
    (#517: each ring atom was its own ring, so atoms 4.5-7A apart were
    joined whatever their rings' centroids)."""
    df = read_pdb_to_dataframe(DATA_PATH)
    func = distance.add_aromatic_interactions
    residue_edges = get_edges_by_bond_type(
        _interaction_graph(func, df), "aromatic"
    )
    config = ProteinGraphConfig(
        granularity="atom", edge_construction_functions=[func]
    )
    g = construct_graph(config=config, df=df, name="test")
    ring_atoms = {}
    for n in g:
        residue = n.rsplit(":", 1)[0]
        resname = n.split(":")[1]
        if (
            resname in AROMATIC_RESIS
            and n.rsplit(":", 1)[1] in (distance.AA_RING_ATOMS[resname])
        ):
            ring_atoms.setdefault(residue, []).append(n)
    expected = {
        frozenset((a, b))
        for u, v in residue_edges
        for a, b in product(ring_atoms[u], ring_atoms[v])
    }
    assert residue_edges
    assert {frozenset(e) for e in get_edges_by_bond_type(g, "aromatic")} == (
        expected
    )


def test_compute_ring_normal_atom_order():
    """The normal is taken from the normal atoms in RING_NORMAL_ATOMS order,
    whatever the order of the ring's rows."""
    df = read_pdb_to_dataframe(DATA_PATH)
    ring = distance.get_ring_atoms(
        df.loc[_residue_atoms(df, "A:PHE:33")], "PHE"
    )
    np.testing.assert_allclose(
        distance.compute_ring_normal(ring.iloc[::-1]),
        distance.compute_ring_normal(ring),
    )


def test_compute_ring_normal_missing_atom():
    df = read_pdb_to_dataframe(DATA_PATH)
    ring = distance.get_ring_atoms(
        df.loc[_residue_atoms(df, "A:PHE:33")], "PHE"
    )
    with pytest.raises(ValueError, match="normal atoms"):
        distance.compute_ring_normal(ring.loc[ring["atom_name"] != "CE2"])
