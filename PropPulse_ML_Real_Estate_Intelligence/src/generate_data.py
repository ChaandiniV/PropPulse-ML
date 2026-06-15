from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42

CITY_AREAS = {
    "Dubai": ["Dubai Marina", "Downtown Dubai", "Business Bay", "JVC", "Dubai Hills", "Deira"],
    "Abu Dhabi": ["Al Reem Island", "Yas Island", "Khalifa City", "Saadiyat Island", "Al Raha"],
    "Sharjah": ["Al Majaz", "Al Nahda", "Muwaileh", "Al Khan", "Tilal City"],
    "Ajman": ["Al Rashidiya", "Al Nuaimiya", "Ajman Downtown", "Al Mowaihat"],
}

BASE_PSF = {
    "Dubai Marina": 1850, "Downtown Dubai": 2450, "Business Bay": 1750, "JVC": 1150,
    "Dubai Hills": 1900, "Deira": 900, "Al Reem Island": 1350, "Yas Island": 1550,
    "Khalifa City": 950, "Saadiyat Island": 2100, "Al Raha": 1450, "Al Majaz": 700,
    "Al Nahda": 650, "Muwaileh": 620, "Al Khan": 780, "Tilal City": 690,
    "Al Rashidiya": 520, "Al Nuaimiya": 480, "Ajman Downtown": 500, "Al Mowaihat": 560,
}

PROPERTY_MULTIPLIER = {"Apartment": 1.0, "Villa": 1.18, "Townhouse": 1.10, "Penthouse": 1.42}


def generate_listings(n_rows: int = 12_000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = rng.choice(list(CITY_AREAS), size=n_rows, p=[0.55, 0.22, 0.15, 0.08])
    areas = np.array([rng.choice(CITY_AREAS[city]) for city in cities])
    property_type = rng.choice(["Apartment", "Villa", "Townhouse", "Penthouse"], size=n_rows, p=[0.67, 0.15, 0.14, 0.04])
    bedrooms = np.clip(rng.poisson(2.1, size=n_rows), 0, 7)
    bathrooms = np.maximum(1, bedrooms + rng.integers(0, 3, size=n_rows))
    size_base = 480 + bedrooms * 420 + (property_type == "Villa") * 1400 + (property_type == "Townhouse") * 850 + (property_type == "Penthouse") * 1200
    size_sqft = np.clip(rng.normal(size_base, 180 + bedrooms * 70), 280, 8500).round(0)
    property_age = np.clip(rng.gamma(2.2, 3.0, size=n_rows), 0, 35).round(1)
    furnished = rng.choice(["Unfurnished", "Semi-Furnished", "Furnished"], size=n_rows, p=[0.46, 0.25, 0.29])
    parking_spaces = np.clip((bedrooms > 0).astype(int) + rng.integers(0, 3, size=n_rows), 0, 5)
    image_count = np.clip(rng.poisson(10, size=n_rows) + 1, 1, 35)
    description_length = np.clip(rng.normal(520, 220, size=n_rows), 20, 1800).round(0)
    verified = rng.choice([0, 1], size=n_rows, p=[0.28, 0.72])
    seller_type = rng.choice(["Agency", "Owner", "Developer"], size=n_rows, p=[0.63, 0.22, 0.15])
    premium_listing = rng.choice([0, 1], size=n_rows, p=[0.83, 0.17])
    has_balcony = rng.choice([0, 1], size=n_rows, p=[0.32, 0.68])
    has_pool = rng.choice([0, 1], size=n_rows, p=[0.48, 0.52])
    has_gym = rng.choice([0, 1], size=n_rows, p=[0.36, 0.64])
    days_online = np.clip(rng.gamma(2.2, 14, size=n_rows), 1, 180).round(0)

    psf = np.array([BASE_PSF[a] for a in areas], dtype=float)
    type_mult = np.array([PROPERTY_MULTIPLIER[p] for p in property_type])
    furnished_mult = np.where(furnished == "Furnished", 1.08, np.where(furnished == "Semi-Furnished", 1.035, 1.0))
    age_discount = np.clip(1 - property_age * 0.008, 0.76, 1.0)
    amenity_mult = 1 + has_balcony * 0.018 + has_pool * 0.035 + has_gym * 0.025 + parking_spaces * 0.009
    noise = rng.lognormal(mean=0.0, sigma=0.11, size=n_rows)
    price_aed = size_sqft * psf * type_mult * furnished_mult * age_discount * amenity_mult * noise
    price_aed = np.clip(price_aed, 180_000, 42_000_000).round(-3)

    price_per_sqft = price_aed / size_sqft
    competitiveness = np.exp(-np.abs(price_per_sqft - psf) / np.maximum(psf, 1))
    inquiry_lambda = 3 + 16 * competitiveness + 4 * verified + 5 * premium_listing + image_count * 0.18 - days_online * 0.025
    inquiries_30d = np.clip(rng.poisson(np.clip(inquiry_lambda, 0.5, 60)), 0, 120)

    quality_score = (
        0.25 * verified
        + 0.18 * np.clip(image_count / 18, 0, 1)
        + 0.17 * np.clip(description_length / 900, 0, 1)
        + 0.12 * premium_listing
        + 0.10 * has_balcony
        + 0.08 * has_pool
        + 0.05 * has_gym
        + 0.05 * np.clip(parking_spaces / 3, 0, 1)
    )
    quality_score = np.clip(quality_score + rng.normal(0, 0.035, size=n_rows), 0, 1)
    high_quality = (quality_score >= 0.64).astype(int)

    df = pd.DataFrame({
        "listing_id": [f"L{i:07d}" for i in range(1, n_rows + 1)],
        "city": cities,
        "area": areas,
        "property_type": property_type,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "size_sqft": size_sqft,
        "property_age_years": property_age,
        "furnished": furnished,
        "parking_spaces": parking_spaces,
        "image_count": image_count,
        "description_length": description_length,
        "verified": verified,
        "seller_type": seller_type,
        "premium_listing": premium_listing,
        "has_balcony": has_balcony,
        "has_pool": has_pool,
        "has_gym": has_gym,
        "days_online": days_online,
        "inquiries_30d": inquiries_30d,
        "quality_score": quality_score.round(4),
        "high_quality": high_quality,
        "price_aed": price_aed,
    })

    # Introduce realistic data-quality issues for the cleaning pipeline.
    missing_idx = rng.choice(df.index, size=int(n_rows * 0.018), replace=False)
    df.loc[missing_idx[: len(missing_idx)//3], "description_length"] = np.nan
    df.loc[missing_idx[len(missing_idx)//3: 2*len(missing_idx)//3], "property_age_years"] = np.nan
    df.loc[missing_idx[2*len(missing_idx)//3:], "furnished"] = None

    outlier_idx = rng.choice(df.index, size=int(n_rows * 0.005), replace=False)
    df.loc[outlier_idx, "price_aed"] *= rng.choice([0.25, 2.8], size=len(outlier_idx))

    duplicate_rows = df.sample(n=180, random_state=seed)
    df = pd.concat([df, duplicate_rows], ignore_index=True)
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "raw" / "uae_property_listings_synthetic.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_listings()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
