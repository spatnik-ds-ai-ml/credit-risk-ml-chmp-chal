# Credit Risk ML: Python CI Demonstration

A small, reproducible portfolio project showcasing **Python, scikit-learn, model evaluation, automated tests, Git workflows, and CI**. Designed as a public demonstration of skills transferable from credit risk modelling to data science engineering.

> **Data disclaimer:** All data are generated synthetically using `sklearn.datasets.make_classification`. No bank, customer, proprietary, or confidential data are used. The output is **not** a validated probability-of-default model, and the performance thresholds are illustrative, not regulatory standards.

## What it does
- Generates synthetic, imbalanced binary classification data.
- Trains a Random Forest classifier on a stratified training split.
- Calculates ROC-AUC, Gini and Brier score on a held-out test split.
- Runs four automated tests, including reproducibility and illustrative discrimination checks.
- Includes **Azure Pipelines** and **GitHub Actions** CI definitions.

## Quick start

Requires Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python -m src.model
python -m pytest tests -v
```

## Azure DevOps
1. Create an Azure DevOps project and an Azure Repos Git repository.
2. Push these files to the `main` branch.
3. In **Pipelines**, create a pipeline from the existing `azure-pipelines.yml` file.
4. In **Repos > Branches > main > Branch policies**, add a **Build validation** policy using the pipeline. This is important: Azure Repos PR validation is configured by branch policy, not by YAML `pr:` triggers.
5. Create a feature branch and pull request to see validation run.

## GitHub
Push this repository to GitHub. The included `.github/workflows/python-ci.yml` runs tests on pushes and pull requests to `main`.

## Suggested next enhancements
- Add calibration plots and a calibration-in-the-large test.
- Add input-schema validation and drift monitoring.
- Pin dependencies in a lockfile and add a security scan.
- Publish model evaluation artifacts from the pipeline.

## CV description (use after publishing and testing)
**Portfolio project:** Built a reproducible Python credit-risk classification demo with Random Forest, ROC-AUC/Gini/Brier evaluation, pytest tests, and Azure DevOps/GitHub CI configuration using synthetic data.
