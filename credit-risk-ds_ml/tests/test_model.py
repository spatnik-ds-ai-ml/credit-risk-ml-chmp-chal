import pytest
from src.model import run_experiment


@pytest.fixture(scope="module")
def metrics():
    return run_experiment()


def test_train_test_split(metrics):
    assert metrics["train_rows"] == 1125
    assert metrics["test_rows"] == 375


def test_discrimination(metrics):
    # Demonstration-only threshold; not a regulatory acceptance criterion.
    assert metrics["roc_auc"] >= 0.70
    assert metrics["gini"] == pytest.approx(2 * metrics["roc_auc"] - 1)


def test_probability_quality(metrics):
    assert 0 <= metrics["brier_score"] <= 1


def test_reproducible():
    assert run_experiment() == run_experiment()
