from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger("proppulse")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "uae_property_listings_synthetic.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "listings_clean.csv"
DB_PATH = ROOT / "outputs" / "proppulse.db"
METRICS_PATH = ROOT / "outputs" / "model_metrics.json"

FEATURES = [
    "city", "area", "property_type", "bedrooms", "bathrooms", "size_sqft",
    "property_age_years", "furnished", "parking_spaces", "image_count",
    "description_length", "verified", "seller_type", "premium_listing",
    "has_balcony", "has_pool", "has_gym", "days_online", "inquiries_30d",
]
CATEGORICAL = ["city", "area", "property_type", "furnished", "seller_type"]


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    initial_rows = len(df)
    duplicate_count = int(df.duplicated(subset=["listing_id"]).sum())
    df = df.drop_duplicates(subset=["listing_id"], keep="first").copy()

    for col in ["description_length", "property_age_years"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df.groupby("property_type")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
    df["furnished"] = df["furnished"].fillna("Unknown")

    df = df[(df["size_sqft"] >= 250) & (df["size_sqft"] <= 10_000)]
    df = df[(df["price_aed"] >= 100_000) & (df["price_aed"] <= 50_000_000)]
    df["price_per_sqft"] = df["price_aed"] / df["size_sqft"]

    group_cols = ["city", "area", "property_type"]
    med = df.groupby(group_cols)["price_per_sqft"].transform("median")
    absolute_deviation = (df["price_per_sqft"] - med).abs()
    mad = absolute_deviation.groupby([df[c] for c in group_cols]).transform("median")
    robust_z = 0.6745 * (df["price_per_sqft"] - med) / mad.replace(0, np.nan)
    df["price_anomaly_rule"] = (robust_z.abs().fillna(0) > 4.5).astype(int)

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicate_count,
        "final_rows": len(df),
        "missing_values_after_cleaning": int(df[FEATURES].isna().sum().sum()),
        "rule_based_price_anomalies": int(df["price_anomaly_rule"].sum()),
    }
    return df, report


def encode_features(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    encoded = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, dtype=float)
    encoded = encoded.astype(float)
    if columns is not None:
        encoded = encoded.reindex(columns=columns, fill_value=0.0)
    return encoded, list(encoded.columns)


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    quantiles = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    exp_bins = pd.cut(expected, bins=quantiles, include_lowest=True)
    act_bins = pd.cut(actual, bins=quantiles, include_lowest=True)
    exp_pct = exp_bins.value_counts(normalize=True, sort=False).replace(0, 1e-6)
    act_pct = act_bins.value_counts(normalize=True, sort=False).reindex(exp_pct.index, fill_value=1e-6).replace(0, 1e-6)
    return float(((act_pct - exp_pct) * np.log(act_pct / exp_pct)).sum())


def train_and_evaluate(df: pd.DataFrame) -> dict[str, Any]:
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["city"])
    x_train, feature_columns = encode_features(train_df)
    x_test, _ = encode_features(test_df, feature_columns)

    price_model = LGBMRegressor(
        n_estimators=80, learning_rate=0.045, num_leaves=31,
        max_depth=-1, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=42, verbosity=-1, n_jobs=1
    )
    price_model.fit(x_train, np.log1p(train_df["price_aed"]))
    pred = np.expm1(price_model.predict(x_test))
    mae = mean_absolute_error(test_df["price_aed"], pred)
    rmse = mean_squared_error(test_df["price_aed"], pred) ** 0.5
    r2 = r2_score(test_df["price_aed"], pred)
    mape = float(np.mean(np.abs((test_df["price_aed"] - pred) / test_df["price_aed"])) * 100)

    quality_model = LGBMClassifier(
        n_estimators=70, learning_rate=0.05, num_leaves=31,
        max_depth=-1, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=42, verbosity=-1, n_jobs=1
    )
    quality_model.fit(x_train, train_df["high_quality"])
    q_pred = quality_model.predict(x_test)
    q_prob = quality_model.predict_proba(x_test)[:, 1]

    anomaly_features = df[["price_per_sqft", "size_sqft", "days_online", "inquiries_30d", "image_count"]].astype(float)
    iso = IsolationForest(contamination=0.012, random_state=42, n_estimators=70, n_jobs=1)
    iso_pred = iso.fit_predict(anomaly_features)
    df["anomaly_flag"] = (iso_pred == -1).astype(int)
    df["anomaly_score"] = -iso.score_samples(anomaly_features)

    drift = {
        "size_sqft_psi": round(population_stability_index(train_df["size_sqft"], test_df["size_sqft"]), 6),
        "price_per_sqft_psi": round(population_stability_index(train_df["price_per_sqft"], test_df["price_per_sqft"]), 6),
        "days_online_psi": round(population_stability_index(train_df["days_online"], test_df["days_online"]), 6),
    }

    metrics = {
        "dataset": {"clean_rows": int(len(df)), "train_rows": int(len(train_df)), "test_rows": int(len(test_df)), "features": len(feature_columns)},
        "price_model": {"mae_aed": round(float(mae), 2), "rmse_aed": round(float(rmse), 2), "r2": round(float(r2), 4), "mape_percent": round(mape, 2)},
        "quality_model": {"accuracy": round(float(accuracy_score(test_df["high_quality"], q_pred)), 4), "f1": round(float(f1_score(test_df["high_quality"], q_pred)), 4), "roc_auc": round(float(roc_auc_score(test_df["high_quality"], q_prob)), 4)},
        "anomaly_detection": {"isolation_forest_flags": int(df["anomaly_flag"].sum()), "rule_based_flags": int(df["price_anomaly_rule"].sum())},
        "drift_monitoring": drift,
    }

    ROOT.joinpath("models").mkdir(exist_ok=True)
    joblib.dump({"model": price_model, "feature_columns": feature_columns}, ROOT / "models" / "price_model.joblib")
    joblib.dump({"model": quality_model, "feature_columns": feature_columns}, ROOT / "models" / "quality_model.joblib")
    joblib.dump(iso, ROOT / "models" / "anomaly_model.joblib")
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    return metrics


def write_sqlite(df: pd.DataFrame) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("listings", conn, if_exists="replace", index=False)
        conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_listing_city_area ON listings(city, area);
            CREATE INDEX IF NOT EXISTS idx_listing_type ON listings(property_type);
            CREATE INDEX IF NOT EXISTS idx_listing_price ON listings(price_aed);
            CREATE INDEX IF NOT EXISTS idx_listing_quality ON listings(high_quality, anomaly_flag);
        """)


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    clean, quality_report = clean_data(raw)
    metrics = train_and_evaluate(clean)
    metrics["data_quality"] = quality_report
    write_sqlite(clean)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Pipeline complete. Metrics written to %s", METRICS_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
