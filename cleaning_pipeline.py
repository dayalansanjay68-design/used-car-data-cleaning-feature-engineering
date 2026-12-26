"""
Reusable data-cleaning and feature-engineering pipeline.
VirtualWorks Data Science Internship — Task 2.

Run:
    python cleaning_pipeline.py

The function clean_listings(df) copies its input and returns cleaned,
feature-engineered, one-hot encoded, and scaled data.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

REFERENCE_YEAR = 2025  # follows the supplied starter/template example

def _log(log_rows, step, before, after, reason):
    log_rows.append({
        "Step": step,
        "Rows before": int(before),
        "Rows after": int(after),
        "Rows removed": int(before - after),
        "What / why": reason
    })
    print(f"{step:42s} rows before: {before:5d}  after: {after:5d}")

def clean_listings(df: pd.DataFrame, return_log: bool = False):
    """Clean raw used-car listings. Returns a dataframe (and optionally log)."""
    data = df.copy()
    log_rows = []

    before = len(data)
    data = data.drop_duplicates()
    _log(log_rows, "1. Remove exact duplicate rows", before, len(data),
         "Exact repeated records add no new information.")

    before = len(data)
    comparison_cols = [c for c in data.columns if c != "listing_id"]
    data = data.drop_duplicates(subset=comparison_cols, keep="first")
    _log(log_rows, "2. Remove reposted listings", before, len(data),
         "Rows identical in every field except listing_id are treated as reposts; keep the first.")

    before = len(data)
    for col in ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]:
        data[col] = data[col].astype("string").str.strip()
    data["fuel"] = data["fuel"].str.lower().replace({
    "petrol": "Petrol",
    "diesel": "Diesel",
    "cng": "CNG",
    "electric": "Electric"
})
    data["transmission"] = data["transmission"].replace({
        "M": "Manual", "A": "Automatic", "m": "Manual", "a": "Automatic"
    })
    data["city"] = data["city"].str.lower().replace({
        "bangalore": "bengaluru", "new delhi": "delhi"
    }).str.title()
    # Re-standardize Bengaluru capitalization and remove whitespace-only values.
    data["city"] = data["city"].replace({"Bengaluru": "Bengaluru"})
    for col in ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]:
        data[col] = data[col].replace("", pd.NA)
    _log(log_rows, "3. Standardize category labels", before, len(data),
         "Trim spaces; normalize fuel case, M/A transmission labels, and city aliases (Bangalore/New Delhi).")

    before = len(data)
    numeric_cols = ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    # Explicitly treat physically invalid values as missing for later documented imputation.
    data.loc[(data["year"] < 1990) | (data["year"] > REFERENCE_YEAR), "year"] = np.nan
    data.loc[data["km_driven"] < 0, "km_driven"] = np.nan
    data.loc[data["engine_cc"] <= 0, "engine_cc"] = np.nan
    data.loc[data["mileage_kmpl"] <= 0, "mileage_kmpl"] = np.nan
    data.loc[data["price_lakh"] <= 0, "price_lakh"] = np.nan
    _log(log_rows, "4. Convert numeric types / invalids", before, len(data),
         "Convert numeric columns; impossible years, negative km, non-positive engine/mileage/price become missing.")

    before = len(data)
    # Extreme prices above ₹100 lakh are treated as likely misplaced-decimal/data-entry typos.
    data.loc[data["price_lakh"] > 100, "price_lakh"] = np.nan
    # Very high odometer readings above 500,000 km are capped, not dropped, to retain old/high-use cars.
    data["km_driven"] = data["km_driven"].clip(upper=500_000)
    _log(log_rows, "5. Handle extreme values", before, len(data),
         "Set price > ₹100 lakh to missing as likely typo; cap km above 500,000 to retain records while limiting extreme influence.")

    before = len(data)

    electric = data["fuel"].eq("Electric")

    # Engine capacity imputation
    data.loc[electric & data["engine_cc"].isna(), "engine_cc"] = 0

    non_electric_missing_engine = (~electric) & data["engine_cc"].isna()
    engine_medians = data.loc[~electric].groupby("fuel")["engine_cc"].median()

    if non_electric_missing_engine.any():
        engine_values = data.loc[non_electric_missing_engine, "fuel"].map(engine_medians)
        data.loc[non_electric_missing_engine, "engine_cc"] = engine_values.to_numpy()

    engine_fallback = data.loc[~electric, "engine_cc"].median()
    data["engine_cc"] = data["engine_cc"].fillna(engine_fallback)

    # Mileage imputation
    data.loc[electric & data["mileage_kmpl"].isna(), "mileage_kmpl"] = 0

    missing_mileage = (~electric) & data["mileage_kmpl"].isna()
    mileage_medians = data.loc[~electric].groupby("fuel")["mileage_kmpl"].median()

    if missing_mileage.any():
        mileage_values = data.loc[missing_mileage, "fuel"].map(mileage_medians)
        data.loc[missing_mileage, "mileage_kmpl"] = mileage_values.to_numpy()

    mileage_fallback = data.loc[~electric, "mileage_kmpl"].median()
    data["mileage_kmpl"] = data["mileage_kmpl"].fillna(mileage_fallback)

    # Owners: mode imputation
    owner_mode = data["owners"].mode()

    if not owner_mode.empty:
        data["owners"] = data["owners"].fillna(owner_mode.iloc[0])

    # Year: median imputation
    data["year"] = data["year"].fillna(
        data["year"].median()
    ).round().astype(int)

    # Price: make + body type median, then global median
    missing_price = data["price_lakh"].isna()

    if missing_price.any():
        group_price = data.groupby(
            ["make", "body_type"]
        )["price_lakh"].transform("median")

        data.loc[missing_price, "price_lakh"] = (
            group_price.loc[missing_price].to_numpy()
        )

    data["price_lakh"] = data["price_lakh"].fillna(
        data["price_lakh"].median()
    )

    _log(
        log_rows,
        "6. Impute missing values",
        before,
        len(data),
        "Owners: mode; engine/mileage: fuel-group median; EV values=0; price: make+body median then global median; year: median."
    )
    if return_log:
        return data, pd.DataFrame(log_rows)
    return data

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable derived features before categorical encoding."""
    data = df.copy()
    data["car_age"] = (REFERENCE_YEAR - data["year"]).clip(lower=0)
    data["km_per_year"] = data["km_driven"] / data["car_age"].clip(lower=1)
    data["owner_count"] = data["owners"].map({
        "1st": 1, "2nd": 2, "3rd or more": 3
    }).fillna(1).astype(int)
    data["is_electric"] = data["fuel"].eq("Electric").astype(int)
    data["age_group"] = pd.cut(
        data["car_age"], bins=[-1, 3, 7, 12, 100],
        labels=["0-3 years", "4-7 years", "8-12 years", "13+ years"]
    ).astype("string")
    data["price_per_1000cc"] = np.where(
        data["engine_cc"] > 0,
        data["price_lakh"] / (data["engine_cc"] / 1000),
        0
    )
    return data

def encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categories and append standardized numeric feature columns."""
    data = df.copy()
    categorical = ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type", "age_group"]
    data = pd.get_dummies(data, columns=categorical, prefix=categorical, dtype=int)
    numeric_to_scale = [
        "year", "km_driven", "engine_cc", "mileage_kmpl",
        "car_age", "km_per_year", "owner_count", "price_per_1000cc"
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[numeric_to_scale])
    for idx, col in enumerate(numeric_to_scale):
        data[col + "_scaled"] = scaled[:, idx]
    return data

def run_pipeline(df: pd.DataFrame, return_log: bool = False):
    cleaned, log = clean_listings(df, return_log=True)
    featured = add_features(cleaned)
    before = len(featured)
    encoded = encode_and_scale(featured)
    log = pd.concat([log, pd.DataFrame([{
        "Step": "7. Feature engineering, one-hot encoding and scaling",
        "Rows before": before,
        "Rows after": len(encoded),
        "Rows removed": 0,
        "What / why": "Add six derived features; one-hot encode categorical fields; standardize numeric predictors. Target price_lakh stays in original units."
    }])], ignore_index=True)
    print(f"{'7. Features, encoding and scaling':42s} rows before: {before:5d}  after: {len(encoded):5d}")
    if return_log:
        return encoded, log
    return encoded

if __name__ == "__main__":
    input_path = Path("used_car_listings.csv")
    if not input_path.exists():
        input_path = Path("data") / "used_car_listings.csv"
    raw = pd.read_csv(input_path)
    final_data, cleaning_log = run_pipeline(raw, return_log=True)
    final_data.to_csv("used_car_listings_clean.csv", index=False)
    cleaning_log.to_csv("cleaning_log.csv", index=False)
    print("\\nSaved: used_car_listings_clean.csv and cleaning_log.csv")