from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "outputs" / "proppulse.db"
METRICS = ROOT / "outputs" / "model_metrics.json"

st.set_page_config(page_title="PropPulse ML", page_icon="🏙️", layout="wide")
st.title("PropPulse ML - UAE Real Estate Listing Intelligence")
st.caption("Synthetic-data portfolio project: market analytics, price modelling, quality scoring, anomaly detection and model monitoring.")

@st.cache_data
def load_data() -> pd.DataFrame:
    with sqlite3.connect(DB) as conn:
        return pd.read_sql_query("SELECT * FROM listings", conn)

@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))

if not DB.exists() or not METRICS.exists():
    st.error("Run `python src/generate_data.py` and `python src/pipeline.py` first.")
    st.stop()

df = load_data()
metrics = load_metrics()

city = st.sidebar.multiselect("City", sorted(df.city.unique()), default=sorted(df.city.unique()))
ptype = st.sidebar.multiselect("Property type", sorted(df.property_type.unique()), default=sorted(df.property_type.unique()))
filtered = df[df.city.isin(city) & df.property_type.isin(ptype)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings", f"{len(filtered):,}")
c2.metric("Median price", f"AED {filtered.price_aed.median():,.0f}")
c3.metric("Price model R²", metrics["price_model"]["r2"])
c4.metric("Quality model ROC-AUC", metrics["quality_model"]["roc_auc"])

left, right = st.columns(2)
with left:
    fig = px.box(filtered, x="city", y="price_per_sqft", color="property_type", title="Price per Sq Ft Distribution")
    st.plotly_chart(fig, use_container_width=True)
with right:
    area_summary = filtered.groupby("area", as_index=False).agg(listings=("listing_id", "count"), avg_inquiries=("inquiries_30d", "mean"), avg_quality=("quality_score", "mean"))
    fig = px.scatter(area_summary, x="avg_quality", y="avg_inquiries", size="listings", hover_name="area", title="Listing Quality vs Enquiries")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Anomaly Review Queue")
st.dataframe(filtered.loc[filtered.anomaly_flag.eq(1), ["listing_id", "city", "area", "property_type", "price_aed", "price_per_sqft", "days_online", "inquiries_30d"]].head(200), use_container_width=True)

st.subheader("Model Monitoring")
st.json(metrics["drift_monitoring"])
