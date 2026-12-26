"""Tests for the amino acid constants in graphein.protein.resi_atoms."""

import pytest

from graphein.protein.resi_atoms import (
    GRANTHAM_CHEMICAL_DISTANCE_MATRIX,
    ISOELECTRIC_POINTS,
    SCHNEIDER_WREDE_DISTMAT,
)


def test_isoelectric_point_of_asparagine():
    # Asparagine is neutral (AAindex ZIMJ680104: 5.41); 10.76 is arginine.
    assert ISOELECTRIC_POINTS["ASN"] == pytest.approx(5.41)
    assert ISOELECTRIC_POINTS["ASN"] < ISOELECTRIC_POINTS["HIS"]
    assert ISOELECTRIC_POINTS["ASX"] == pytest.approx(
        (ISOELECTRIC_POINTS["ASP"] + ISOELECTRIC_POINTS["ASN"]) / 2
    )


def test_grantham_matrix_is_grantham():
    grantham = GRANTHAM_CHEMICAL_DISTANCE_MATRIX
    assert grantham != SCHNEIDER_WREDE_DISTMAT
    # Grantham (1974), Table 2: the largest distance is Cys-Trp, 215.
    assert grantham["CW"] == 215
    assert grantham["AC"] == 195
    assert grantham["IL"] == 5
    assert max(grantham.values()) == 215
    # Grantham's distance is symmetric; Schneider-Wrede's is not.
    assert all(v == grantham[k[::-1]] for k, v in grantham.items())
