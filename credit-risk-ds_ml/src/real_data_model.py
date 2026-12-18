"""Champion-Challenger modelling on UCI credit card default data."""

from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from xgboost import XGBClassifier


def load_data():

    path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "credit_card_default.csv"
    )

    df = pd.read_csv(path)

    # Exclude identifier and demographic characteristics
    excluded = ["ID", "Y", "X2", "X3", "X4", "X5"]

    X = df.drop(columns=excluded)
    y = df["Y"]

    return X, y


def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, probabilities)

    return {
        "roc_auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "brier_score": round(
            float(brier_score_loss(y, probabilities)), 4
        )
    }


def run_real_data_experiment():

    X, y = load_data()

    # 60% training, 20% validation, 20% testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )

    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=1
        ),

        "XGBoost": XGBClassifier(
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
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        results[name] = {
            "validation": evaluate_model(
                model, X_val, y_val
            ),
            "test": evaluate_model(
                model, X_test, y_test
            )
        }

    return results


if __name__ == "__main__":

    results = run_real_data_experiment()

    print(json.dumps(results, indent=2))
