"""
SHAP Explainability for Real-World Credit Risk Modelling.

Dataset:
UCI Default of Credit Card Clients

Model:
XGBoost

Outputs:
1. Real-data SHAP feature importance
2. Real-data SHAP beeswarm plot
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.real_data_model import load_data


# --------------------------------------------------
# 1. Define meaningful feature names
# --------------------------------------------------

FEATURE_NAMES = {
    "X1": "Credit_Limit",

    "X6": "Repayment_Status_Sep",
    "X7": "Repayment_Status_Aug",
    "X8": "Repayment_Status_Jul",
    "X9": "Repayment_Status_Jun",
    "X10": "Repayment_Status_May",
    "X11": "Repayment_Status_Apr",

    "X12": "Bill_Amount_Sep",
    "X13": "Bill_Amount_Aug",
    "X14": "Bill_Amount_Jul",
    "X15": "Bill_Amount_Jun",
    "X16": "Bill_Amount_May",
    "X17": "Bill_Amount_Apr",

    "X18": "Payment_Amount_Sep",
    "X19": "Payment_Amount_Aug",
    "X20": "Payment_Amount_Jul",
    "X21": "Payment_Amount_Jun",
    "X22": "Payment_Amount_May",
    "X23": "Payment_Amount_Apr"
}


# --------------------------------------------------
# 2. Load and split the real dataset
# --------------------------------------------------

def prepare_data():

    X, y = load_data()

    # Replace generic names with financial descriptions
    X = X.rename(columns=FEATURE_NAMES)

    # Same 60/20/20 split as real_data_model.py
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

    return X_train, X_val, X_test, y_train, y_val, y_test


# --------------------------------------------------
# 3. Train the XGBoost model
# --------------------------------------------------

def train_xgboost(X_train, y_train):

    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()

    scale_pos_weight = negative / positive

    model = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    return model


# --------------------------------------------------
# 4. Generate SHAP explanations
# --------------------------------------------------

def generate_real_data_shap():

    print("Loading real credit risk dataset...")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    print("Training XGBoost model...")

    model = train_xgboost(X_train, y_train)

    # Use 500 held-out observations for explainability
    X_sample = X_test.sample(
        n=min(500, len(X_test)),
        random_state=42
    )

    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    shap_values = explainer(X_
