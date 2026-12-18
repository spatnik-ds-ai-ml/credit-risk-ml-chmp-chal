# Credit Risk Machine Learning
## Champion–Challenger Modelling & CI/CD

### 1. Project Overview

This project demonstrates an end-to-end machine learning
workflow for credit risk classification using Python
and synthetically generated data.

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

All datasets are synthetic. No confidential banking
or customer information is used.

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

### 3. Model Development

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

### 4. Model Performance Evaluation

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

#### SHAP Global Feature Importance

![SHAP Feature Importance](credit-risk-ds_ml/results/shap_feature_importance.png)

#### SHAP Beeswarm Analysis

![SHAP Beeswarm Plot](credit-risk-ds_ml/results/shap_beeswarm.png)
---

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
