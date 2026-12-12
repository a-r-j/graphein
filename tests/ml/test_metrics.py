"""Tests for structure similarity metrics."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("torchmetrics")

from graphein.ml.metrics.tm_score import tm_score  # noqa: E402


def _reference_tm_score(y_hat, y):
    # TM-score/TM-align: d0 = 1.24 (L - 15)^(1/3) - 1.8, and 0.5 for L <= 21
    length = len(y)
    d0 = 1.24 * np.cbrt(length - 15) - 1.8 if length > 21 else 0.5
    d = np.linalg.norm(y_hat - y, axis=1)
    return np.sum(1 / (1 + (d / d0) ** 2)) / length


@pytest.mark.parametrize("length", [5, 10, 15, 18, 21, 22, 50, 150])
def test_tm_score_matches_reference(length):
    rng = np.random.default_rng(length)
    y = rng.normal(scale=5.0, size=(length, 3))
    y_hat = y + rng.normal(scale=1.0, size=(length, 3))
    score = tm_score(torch.tensor(y_hat), torch.tensor(y))
    assert float(score) == pytest.approx(
        _reference_tm_score(y_hat, y), rel=1e-5
    )


@pytest.mark.parametrize("length", [5, 15, 18, 50])
def test_tm_score_bounds(length):
    y = torch.zeros(length, 3)
    assert float(tm_score(y, y)) == pytest.approx(1.0)
    far = y + torch.tensor([0.0, 0.0, 1000.0])
    assert 0.0 <= float(tm_score(far, y)) < 1e-3
