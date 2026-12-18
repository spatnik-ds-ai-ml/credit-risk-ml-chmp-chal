"""Reproducible demonstration PD-style classifier on synthetic data."""
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split


def run_experiment(random_state=42):
    X, y = make_classification(
        n_samples=1500, n_features=12, n_informative=6,
        n_redundant=2, weights=[0.85, 0.15], flip_y=0.01,
        random_state=random_state,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )
    model = RandomForestClassifier(
        n_estimators=150, min_samples_leaf=5, random_state=random_state,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "gini": float(2 * roc_auc_score(y_test, scores) - 1),
        "brier_score": float(brier_score_loss(y_test, scores)),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_experiment(), indent=2))
