"""SHAP explainability for a synthetic XGBoost credit risk model."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap

from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def generate_shap_analysis():

    # 1. Generate synthetic data
    X, y = make_classification(
        n_samples=1500,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.85, 0.15],
        flip_y=0.01,
        random_state=42
    )

    feature_names = [
        f"Feature_{i}" for i in range(12)
    ]

    X = pd.DataFrame(
        X,
        columns=feature_names
    )

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    # 3. Train XGBoost
    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative / positive,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    # 4. Calculate SHAP values
    explainer = shap.TreeExplainer(model)

    shap_values = explainer(X_test)

    # 5. Create output directory
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # 6. Feature importance bar chart
    shap.plots.bar(
        shap_values,
        show=False
    )

    plt.savefig(
        output_dir / "shap_feature_importance.png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close()

    # 7. SHAP beeswarm plot
    shap.plots.beeswarm(
        shap_values,
        show=False
    )

    plt.savefig(
        output_dir / "shap_beeswarm.png",
        bbox_inches="tight",
        dpi=150
    )

    plt.close()

    print("SHAP analysis completed successfully.")

    return shap_values


if __name__ == "__main__":
    generate_shap_analysis()
