# Data Dictionary

Dataset: Default of Credit Card Clients
Source: UCI Machine Learning Repository
Dataset ID: 350

| Variable | Description |
|----------|-------------|
| ID | Customer record identifier |
| X1 | Credit limit |
| X2 | Sex |
| X3 | Education level |
| X4 | Marital status |
| X5 | Age |
| X6-X11 | Historical repayment status |
| X12-X17 | Monthly bill amounts |
| X18-X23 | Previous payment amounts |
| Y | Default payment next month |

## Modelling Decisions

The primary modelling experiment excludes:

- ID: Record identifier
- X2: Sex
- X3: Education
- X4: Marital status
- X5: Age

The exclusion of demographic variables is a
deliberate modelling choice for this portfolio
experiment.

A secondary experiment may evaluate the
predictive impact of including these variables.

## Data Quality Considerations

- No missing values were identified.
- The dataset contains 30,000 observations.
- The observed default rate is 22.12%.
- Repayment-status codes require careful interpretation.
- Negative bill balances should not automatically
  be treated as invalid observations.

## Reference

Yeh, I. (2009).
Default of Credit Card Clients.
UCI Machine Learning Repository.
DOI: 10.24432/C55S3H
