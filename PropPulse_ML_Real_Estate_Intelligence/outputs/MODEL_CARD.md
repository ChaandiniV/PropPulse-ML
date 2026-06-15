# PropPulse ML - Model Card

## Scope
A reproducible portfolio project using a **synthetic UAE real-estate marketplace dataset**. It demonstrates the end-to-end ML lifecycle without scraping or using confidential platform data.

## Dataset
- Clean listings: 12,000
- Train/test rows: 9,600 / 2,400
- Model features: 49

## Price Model
- R2: 0.919
- MAE: AED 310,747
- RMSE: AED 610,822
- MAPE: 11.34%

## Listing Quality Model
- Accuracy: 0.9054
- F1: 0.8787
- ROC-AUC: 0.9741

## Monitoring
- Isolation Forest flags: 144
- Rule-based price anomaly flags: 64
- PSI values: {'size_sqft_psi': 0.005136, 'price_per_sqft_psi': 0.002509, 'days_online_psi': 0.005379}

## Responsible Use
This project is for educational demonstration only. Predictions are not valuations and should not be used for financial or real-estate decisions.
