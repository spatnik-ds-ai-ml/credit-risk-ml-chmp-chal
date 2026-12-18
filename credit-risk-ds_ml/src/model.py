"""Champion-Challenger Credit Risk Modelling Framework."""

import json

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from xgboost import XGBClassifier


def generate_data(random_state=42):

    X, y = make_classification(
        n_samples=1500,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.85, 0.15],
        flip_y=0.01,
        random_state=random_state
    )

    return train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        random_state=random_state
    )


def calculate_metrics(y_true, predictions):

    auc = roc_auc_score(y_true, predictions)

    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "brier_score": float(
            brier_score_loss(y_true, predictions)
        )
    }


def compare_models(random_state=42):

    X_train, X_test, y_train, y_test = generate_data(
        random_state
    )

    # Calculate class imbalance from training data
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    models = {

        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=random_state
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1
        )
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict_proba(X_test)[:, 1]

        results[name] = calculate_metrics(
            y_test,
            predictions
        )

    return results


def run_experiment(random_state=42):
    """
    Preserve compatibility with existing Random Forest tests.
    """

    results = compare_models(random_state)

    return {
        **results["Random Forest"],
        "train_rows": 1125,
        "test_rows": 375
    }


if __name__ == "__main__":

    results = compare_models()

    print(json.dumps(results, indent=2))
