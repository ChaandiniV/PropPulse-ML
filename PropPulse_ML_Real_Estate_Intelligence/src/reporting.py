from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "outputs" / "proppulse.db"
OUT = ROOT / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with sqlite3.connect(DB) as conn:
        city = pd.read_sql_query("""
            SELECT city, COUNT(*) listings, ROUND(AVG(price_aed),0) avg_price_aed,
                   ROUND(AVG(price_per_sqft),1) avg_price_per_sqft,
                   ROUND(AVG(inquiries_30d),1) avg_inquiries
            FROM listings GROUP BY city ORDER BY listings DESC
        """, conn)
        risk = pd.read_sql_query("""
            SELECT area, property_type, COUNT(*) listings,
                   SUM(anomaly_flag) anomaly_flags,
                   ROUND(100.0*SUM(anomaly_flag)/COUNT(*),2) anomaly_rate_pct
            FROM listings GROUP BY area, property_type
            HAVING COUNT(*) >= 100 ORDER BY anomaly_rate_pct DESC LIMIT 20
        """, conn)
        quality = pd.read_sql_query("""
            SELECT seller_type, verified, COUNT(*) listings,
                   ROUND(AVG(quality_score),3) avg_quality,
                   ROUND(AVG(inquiries_30d),1) avg_inquiries
            FROM listings GROUP BY seller_type, verified
            ORDER BY seller_type, verified
        """, conn)

    city.to_csv(OUT / "city_market_summary.csv", index=False)
    risk.to_csv(OUT / "listing_anomaly_summary.csv", index=False)
    quality.to_csv(OUT / "listing_quality_summary.csv", index=False)

    plt.figure(figsize=(8, 4.7))
    plt.bar(city["city"], city["avg_price_per_sqft"])
    plt.title("Average Price per Sq Ft by UAE Market")
    plt.ylabel("AED / sq ft")
    plt.tight_layout()
    plt.savefig(OUT / "avg_price_per_sqft_by_city.png", dpi=180)
    plt.close()

    metrics = json.loads((OUT / "model_metrics.json").read_text(encoding="utf-8"))
    summary = f"""# PropPulse ML - Model Card\n\n## Scope\nA reproducible portfolio project using a **synthetic UAE real-estate marketplace dataset**. It demonstrates the end-to-end ML lifecycle without scraping or using confidential platform data.\n\n## Dataset\n- Clean listings: {metrics['dataset']['clean_rows']:,}\n- Train/test rows: {metrics['dataset']['train_rows']:,} / {metrics['dataset']['test_rows']:,}\n- Model features: {metrics['dataset']['features']}\n\n## Price Model\n- R2: {metrics['price_model']['r2']}\n- MAE: AED {metrics['price_model']['mae_aed']:,.0f}\n- RMSE: AED {metrics['price_model']['rmse_aed']:,.0f}\n- MAPE: {metrics['price_model']['mape_percent']}%\n\n## Listing Quality Model\n- Accuracy: {metrics['quality_model']['accuracy']}\n- F1: {metrics['quality_model']['f1']}\n- ROC-AUC: {metrics['quality_model']['roc_auc']}\n\n## Monitoring\n- Isolation Forest flags: {metrics['anomaly_detection']['isolation_forest_flags']:,}\n- Rule-based price anomaly flags: {metrics['anomaly_detection']['rule_based_flags']:,}\n- PSI values: {metrics['drift_monitoring']}\n\n## Responsible Use\nThis project is for educational demonstration only. Predictions are not valuations and should not be used for financial or real-estate decisions.\n"""
    (OUT / "MODEL_CARD.md").write_text(summary, encoding="utf-8")
    print("Reporting outputs created.")


if __name__ == "__main__":
    main()
