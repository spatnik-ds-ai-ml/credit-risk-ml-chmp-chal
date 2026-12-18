# Credit Risk Machine Learning
## Champion–Challenger Modelling & CI/CD

### 1. Project Overview

This project demonstrates an end-to-end machine learning
workflow for credit risk classification using Python,
synthetic data and the publicly available UCI Default
of Credit Card Clients dataset.

The objective is to compare traditional statistical
modelling techniques with advanced machine learning
algorithms within a reproducible model development
and validation framework.

Three models are evaluated:

- Logistic Regression (Benchmark / Champion)
- Random Forest (Challenger 1)
- XGBoost (Challenger 2)

The project demonstrates:

- Predictive modelling
- Champion–Challenger model comparison
- Model performance evaluation
- Automated model testing
- Continuous Integration using GitHub Actions
- Reproducible analytical workflows

The project uses synthetic data and a public historical
credit-card dataset. No confidential Rabobank or
proprietary banking data is used.

---

### 2. Technology Stack

| Category | Technologies |
|----------|-------------|
| Programming | Python |
| Machine Learning | scikit-learn, XGBoost |
| Models | Logistic Regression, Random Forest, XGBoost |
| Evaluation | ROC-AUC, Gini, Brier Score |
| Testing | pytest |
| Version Control | Git, GitHub |
| CI/CD | GitHub Actions |
| Azure DevOps | Azure Pipelines YAML configuration |

---

### 3. Synthetic Data Model Development

The project uses a synthetic binary classification
dataset generated using scikit-learn.

Dataset characteristics:

- 1,500 observations
- 12 explanatory features
- 6 informative features
- 2 redundant features
- Approximately 15% positive outcomes
- Stratified training/testing split

The dataset is divided into:

- Training: 75% (1,125 observations)
- Testing: 25% (375 observations)

All three models use the same training and testing
observations to ensure a consistent comparison.

#### Model 1: Logistic Regression

Logistic Regression serves as the traditional
statistical benchmark.

The model uses standardized explanatory variables
and provides a relatively interpretable baseline.

#### Model 2: Random Forest

Random Forest serves as the first machine-learning
challenger.

It combines multiple decision trees to capture
nonlinear relationships and feature interactions.

#### Model 3: XGBoost

XGBoost serves as the second challenger.

It uses gradient-boosted decision trees to model
complex relationships and improve predictive
discrimination.

Class imbalance is addressed using the
scale_pos_weight parameter.

This weighting can affect probability calibration
and therefore requires additional assessment.

---

### 4. Synthetic Data Model Performance Evaluation

Model performance is evaluated using three metrics.

**ROC-AUC**

Measures the ability to discriminate between
positive and negative outcomes.

Higher values indicate stronger discrimination.

**Gini Coefficient**

Calculated as:

Gini = 2 × ROC-AUC - 1

**Brier Score**

Measures the mean squared difference between
predicted probabilities and observed outcomes.

Lower values indicate better probability accuracy.

#### Model Performance Results

| Metric | Logistic Regression | Random Forest | XGBoost |
|--------|---------------------|---------------|---------|
| ROC-AUC | 0.8853 | 0.9506 | **0.9637** |
| Gini | 0.7707 | 0.9012 | **0.9274** |
| Brier Score | 0.0781 | **0.0574** | 0.0640 |

Results were generated using the synthetic
test dataset and the reproducible Python
model comparison workflow.

---

### 5. Champion–Challenger Assessment

#### Discriminatory Performance

XGBoost achieved the highest ROC-AUC of 0.9637.

Random Forest achieved 0.9506, while
Logistic Regression achieved 0.8853.

Both machine-learning challengers demonstrated
stronger discrimination than the benchmark
on the synthetic test dataset.

#### Probability Accuracy

Random Forest achieved the lowest Brier score
of 0.0574.

XGBoost achieved 0.0640, compared with
0.0781 for Logistic Regression.

This indicates that Random Forest produced
the most accurate probability predictions
according to the Brier score.

#### Model Selection Considerations

XGBoost demonstrated the strongest discrimination,
while Random Forest achieved the lowest Brier score.

The results illustrate why model selection should
consider multiple performance dimensions rather
than ROC-AUC alone.

No production champion replacement decision
is made based on these illustrative results.

---

---

## Real-World Credit Risk Champion–Challenger Analysis

### Dataset

**Source:** UCI Default of Credit Card Clients

The experiment extends the synthetic-data framework
to a historical credit-card default dataset.

Dataset characteristics:

- Observations: 30,000
- Explanatory variables available: 23
- Observed default rate: 22.12%
- Training sample: 60%
- Validation sample: 20%
- Test sample: 20%

The primary experiment excludes the customer identifier
and demographic variables (X2–X5).

The remaining features capture credit limits,
repayment history, bill amounts and payment behaviour.

### Model Development

Three models were trained using the same
training, validation and test samples:

1. Logistic Regression: Traditional statistical benchmark
2. Random Forest: Machine-learning challenger
3. XGBoost: Gradient-boosting challenger

Model performance was evaluated using ROC-AUC,
Gini coefficient and Brier score.

### Validation Results

| Metric | Logistic Regression | Random Forest | XGBoost |
|--------|---------------------|---------------|---------|
| ROC-AUC | 0.7055 | 0.7654 | **0.7745** |
| Gini | 0.4110 | 0.5308 | **0.5491** |
| Brier Score | 0.1486 | **0.1396** | 0.1810 |

### Test Results

| Metric | Logistic Regression | Random Forest | XGBoost |
|--------|---------------------|---------------|---------|
| ROC-AUC | 0.7214 | 0.7765 | **0.7848** |
| Gini | 0.4428 | 0.5530 | **0.5696** |
| Brier Score | 0.1444 | **0.1349** | 0.1779 |

Higher ROC-AUC and Gini values indicate stronger
discrimination.

Lower Brier scores indicate better probability accuracy.

### Key Findings

**1. Discriminatory Performance**

XGBoost achieved the highest test ROC-AUC of 0.7848.

Random Forest achieved 0.7765, while Logistic
Regression achieved 0.7214.

Both machine-learning challengers demonstrated
stronger discrimination than the statistical benchmark.

**2. Probability Accuracy**

Random Forest achieved the lowest test Brier
score of 0.1349.

XGBoost achieved a Brier score of 0.1779,
despite having the highest ROC-AUC.

This highlights the importance of evaluating
probability accuracy alongside discrimination.

**3. XGBoost Calibration Considerations**

The XGBoost implementation uses class weighting
through the scale_pos_weight parameter.

Class weighting may affect probability calibration
even when discriminatory performance improves.

Further investigation is planned to compare:

- Weighted XGBoost
- Unweighted XGBoost
- Probability-calibrated XGBoost

The objective is to investigate whether probability
accuracy can be improved while preserving
discriminatory performance.

**4. Champion–Challenger Assessment**

XGBoost demonstrated the strongest discrimination,
while Random Forest achieved the best Brier score.

The results do not establish a definitive
production champion.

Additional validation would be required to assess
calibration, stability, interpretability and
model complexity.

### Limitations

- Historical Taiwanese consumer credit-card dataset
- Single random training/validation/test split
- No out-of-time validation
- No production PD calibration
- No independent model validation
- No production deployment

These results demonstrate model development
and evaluation techniques rather than a
production-ready credit risk model.

---

## Real-World Credit Risk Model Explainability

### Objective

SHAP (SHapley Additive exPlanations) was implemented
to explain predictions from the XGBoost model trained
on the UCI Default of Credit Card Clients dataset.

The analysis evaluates feature contributions using
500 randomly selected observations from the
held-out test sample.

The model uses financial and repayment variables,
excluding customer identifiers and demographic features.

### Global Feature Importance

The following table presents the ten most influential
features ranked by mean absolute SHAP value.

| Rank | Feature | Mean Absolute SHAP |
|------|---------|-------------------|
| 1 | Repayment_Status_Sep | 0.5044 |
| 2 | Credit_Limit | 0.1731 |
| 3 | Payment_Amount_Aug | 0.0979 |
| 4 | Repayment_Status_Aug | 0.0970 |
| 5 | Payment_Amount_Sep | 0.0826 |
| 6 | Payment_Amount_Jul | 0.0808 |
| 7 | Bill_Amount_Sep | 0.0793 |
| 8 | Repayment_Status_Jul | 0.0779 |
| 9 | Repayment_Status_Apr | 0.0687 |
| 10 | Repayment_Status_Jun | 0.0531 |

### Key Findings

**1. Recent Repayment Behaviour**

September repayment status was the most influential
feature, with a mean absolute SHAP value of 0.5044.

Higher repayment-status values generally increased
the model's raw predicted default tendency.

**2. Credit Limit**

Credit limit was the second most influential feature.

Higher credit limits generally contributed negatively
to the model's raw output, while lower credit limits
generally contributed positively.

**3. Historical Payment Amounts**

Payment amounts from August, September and July
were among the most influential variables.

Higher payment amounts generally reduced
the model's raw predicted default tendency.

**4. Historical Repayment Status**

Repayment-status variables from earlier months
also contributed to model predictions.

This suggests that the model uses repayment
patterns across multiple periods.

### Model Explainability Considerations

SHAP values explain how the trained model
uses input variables.

They do not establish causal relationships.

For this binary XGBoost classifier, SHAP values
are generally expressed on the raw log-odds scale,
rather than directly as changes in default probability.

The analysis explains the weighted XGBoost model
used in the Champion–Challenger experiment.

Further work will assess probability calibration,
feature stability and model robustness.

### Limitations

- Explanations are based on 500 held-out observations.
- Results depend on the fitted model and dataset.
- Correlated features can affect SHAP attribution.
- Feature importance does not establish causality.
- The model has not undergone independent validation.

### SHAP Feature Importance

![Real-data SHAP feature importance](credit-risk-ds_ml/results/real_data_shap_importance.png)

### SHAP Beeswarm Plot

![Real-data SHAP beeswarm](credit-risk-ds_ml/results/real_data_shap_beeswarm.png)

### 6. Automated Model Testing

Automated testing is implemented using pytest.

Tests cover:

- Successful model execution
- Training and testing sample sizes
- Model performance thresholds
- Valid ROC-AUC values
- Valid Brier scores
- Correct Gini calculation
- Model reproducibility
- Availability of all three model results

These tests help identify unexpected changes
in model behaviour during development.

Performance thresholds are illustrative and
do not represent regulatory acceptance criteria.

---


### 7. Continuous Integration

GitHub Actions automatically executes the
Python testing workflow when changes are
pushed to the main branch.

The CI pipeline:

1. Checks out the repository
2. Configures the Python environment
3. Installs required dependencies
4. Executes automated tests
5. Runs the model comparison
6. Displays model performance results

This workflow supports reproducibility,
automated quality checks and controlled
model development.

An Azure Pipelines YAML configuration
is also included as a demonstration of
potential Azure DevOps integration.

---

### 8. Model Explainability

A planned enhancement is to implement
SHAP and permutation feature importance.

The objective is to:

- Identify influential synthetic features
- Understand model sensitivity
- Compare feature importance across models
- Improve interpretability of complex models
- Support explainable model development

Since the dataset is synthetic, feature
importance will not be interpreted as
real-world credit risk drivers.

### SHAP Beeswarm Plot

![XGBoost SHAP Beeswarm](credit-risk-ds_ml/results/shap_beeswarm.png)

### SHAP Feature Importance

![XGBoost SHAP Feature Importance](credit-risk-ds_ml/results/shap_feature_importance.png)

### 9. Future Enhancements

Planned improvements include:

- SHAP explainability for XGBoost
- Permutation feature importance
- Probability calibration analysis
- Population Stability Index monitoring
- Out-of-time validation using suitable data
- Automated model comparison reports
- Statistical uncertainty assessment
- Expanded champion–challenger validation

- Real-world XGBoost probability calibration
- SHAP explainability using real financial variables
- Weighted versus unweighted XGBoost comparison
---

### 10. Project Limitations

This project is intended for educational
and portfolio demonstration purposes.

Limitations include:

- Synthetic rather than real banking data
- Single training/testing split
- No out-of-time validation
- No production PD calibration
- No independent regulatory model validation
- No deployment to a production environment

The results demonstrate transferable
machine learning and model engineering
capabilities rather than production-ready
credit risk models.

---

### 11. Project Repository Structure

The project contains:

- `src/model.py`:
  Model development and performance evaluation

- `tests/test_model.py`:
  Automated model tests

- `tests/test_challenger.py`:
  Champion–Challenger metric tests

- `requirements.txt`:
  Python dependencies

- `.github/workflows/python-ci.yml`:
  GitHub Actions CI configuration

- `azure-pipelines.yml`:
  Azure DevOps pipeline configuration

---

### 12. Key Takeaways

This project demonstrates the integration of:

- Traditional statistical modelling
- Advanced machine learning
- Model performance assessment
- Automated testing
- Version control
- Continuous Integration

It highlights how established credit risk
modelling methodologies can be combined
with modern data science engineering practices.
