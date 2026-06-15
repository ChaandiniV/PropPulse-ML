from __future__ import annotations

import pandas as pd

from src.generate_data import generate_listings
from src.pipeline import clean_data, population_stability_index


def test_generate_data_has_expected_columns() -> None:
    df = generate_listings(500)
    required = {"listing_id", "city", "area", "price_aed", "size_sqft", "high_quality"}
    assert required.issubset(df.columns)


def test_clean_data_removes_duplicate_ids_and_missing_features() -> None:
    df = generate_listings(500)
    clean, report = clean_data(df)
    assert clean["listing_id"].is_unique
    assert clean[["description_length", "property_age_years", "furnished"]].isna().sum().sum() == 0
    assert report["final_rows"] <= report["initial_rows"]


def test_psi_is_zero_for_identical_distribution() -> None:
    s = pd.Series(range(100))
    assert abs(population_stability_index(s, s)) < 1e-9
