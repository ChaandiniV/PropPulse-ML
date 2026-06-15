# PropPulse ML - UAE Real Estate Listing Intelligence

An end-to-end machine-learning portfolio project demonstrating the workflow expected in a marketplace Business Intelligence / Data Science team: raw-data quality checks, SQL exploration, feature engineering, statistical modelling, model evaluation, anomaly detection, monitoring and customer-facing reporting.

> **Important:** The project uses a generated synthetic UAE property-listing dataset. It is independent, educational and not affiliated with Bayut, dubizzle or any other marketplace. Predictions are not property valuations.

## Business questions

- Can listing prices be estimated consistently from location, size, property type, amenities and listing metadata?
- Which listings require price or quality review?
- How do verification, content completeness and listing quality relate to enquiries?
- Can the model pipeline expose drift and quality issues before deployment?

## What is included

- 25,000+ synthetic UAE property listings across Dubai, Abu Dhabi, Sharjah and Ajman
- Data validation, duplicate handling, missing-value imputation and robust anomaly rules
- SQL analytical layer using SQLite
- Price regression model
- Listing-quality classification model
- Isolation Forest anomaly detection
- PSI-based drift checks
- Streamlit dashboard
- Model card, CSV outputs, tests and GitHub Actions CI

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python src/generate_data.py
python src/pipeline.py
python src/reporting.py
streamlit run dashboard/app.py
pytest -q
```

## Repository structure

```text
src/          data generation, cleaning, modelling and reporting
data/         raw and processed datasets
models/       trained model artifacts
outputs/      metrics, SQLite database, model card and analytical reports
sql/          business-analysis queries
dashboard/    Streamlit application
tests/        unit tests
.github/      CI workflow
```


## Validated results

The included reproducible run produced the following holdout results:

- **12,000** cleaned listings and **49** encoded features
- Price model: **R² 0.9190**, **11.34% MAPE**, MAE **AED 310,747**
- Listing-quality model: **0.9741 ROC-AUC**, **0.8787 F1**, **90.54% accuracy**
- Anomaly review: **144** Isolation Forest flags and **64** robust price-rule flags
- Drift monitoring: PSI checks for size, price per sq ft and days online
- Automated test suite: **3 tests passed**

## Design choices

- A synthetic data generator makes the project reproducible and legally safe.
- The price model uses a deterministic preprocessing and gradient-boosting pipeline.
- A separate classifier evaluates listing quality, reflecting marketplace operations beyond pure pricing.
- Rule-based and unsupervised anomaly flags support human review rather than automatic enforcement.
- PSI values create a simple monitoring layer for distribution shift.

## Responsible use

The outputs are for portfolio demonstration only. Real marketplace deployment would require verified production data, fairness and bias review, business-owner sign-off, model governance, security controls, monitoring thresholds and controlled rollout.
