from src.model import compare_models


def test_all_models_present():

    results = compare_models()

    assert "Logistic Regression" in results
    assert "Random Forest" in results
    assert "XGBoost" in results


def test_valid_auc():

    results = compare_models()

    for model, metrics in results.items():

        assert 0 <= metrics["roc_auc"] <= 1


def test_valid_brier_score():

    results = compare_models()

    for model, metrics in results.items():

        assert 0 <= metrics["brier_score"] <= 1


def test_gini_calculation():

    results = compare_models()

    for model, metrics in results.items():

        expected_gini = 2 * metrics["roc_auc"] - 1

        assert abs(
            metrics["gini"] - expected_gini
        ) < 1e-10
