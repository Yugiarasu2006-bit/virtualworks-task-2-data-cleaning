"""Reusable cleaning for used_car_listings.csv (Data Science internship, Task 2).

Fill in each step. Keep the order; every step should print the row count before and after,
so your README cleaning-log table matches what the code does.
"""
import pandas as pd


def log_step(name, before, after):
    print(f"{name:45s} rows before: {before:6d}  after: {after:6d}")


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    n = len(df)
    df = df.drop_duplicates()
    log_step("1. exact duplicates", n, len(df))

    n = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "listing_id"], keep="first")
    log_step("2. re-posted listings", n, len(df))

    n = len(df)
    df["fuel"] = df["fuel"].astype("string").str.strip().str.title()
    df["transmission"] = df["transmission"].astype("string").str.strip().str.upper().map(
        {"M": "Manual", "A": "Automatic"}
    ).fillna(df["transmission"].astype("string").str.strip().str.title())
    df["city"] = df["city"].astype("string").str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru", "Mumbai ": "Mumbai"})
    df["owners"] = df["owners"].astype("string").str.strip()
    log_step("3. labels normalized", n, len(df))

    n = len(df)
    for column in ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["listing_id"] = df["listing_id"].astype("string")
    log_step("4. numeric types coercion", n, len(df))

    n = len(df)
    df["year"] = df["year"].mask(~df["year"].between(1980, 2025))
    df["km_driven"] = df["km_driven"].mask((df["km_driven"] <= 0) | (df["km_driven"] > 500_000))
    df.loc[df["price_lakh"] > 100, "price_lakh"] = df.loc[df["price_lakh"] > 100, "price_lakh"] / 100
    df["price_lakh"] = df["price_lakh"].mask((df["price_lakh"] <= 0) | (df["price_lakh"] > 100))
    log_step("5. impossible values/outliers", n, len(df))

    n = len(df)
    electric = df["fuel"].eq("Electric")
    df.loc[electric, "engine_cc"] = 0
    df.loc[electric, "mileage_kmpl"] = 0

    df["engine_cc"] = df["engine_cc"].fillna(
        df.groupby(["make", "body_type"])["engine_cc"].transform("median")
    ).fillna(df["engine_cc"].median())
    df["mileage_kmpl"] = df["mileage_kmpl"].fillna(
        df.groupby(["fuel", "body_type"])["mileage_kmpl"].transform("median")
    ).fillna(df["mileage_kmpl"].median())
    df["km_driven"] = df["km_driven"].fillna(
        df.groupby("year")["km_driven"].transform("median")
    ).fillna(df["km_driven"].median())
    df["price_lakh"] = df["price_lakh"].fillna(
        df.groupby(["year", "body_type"])["price_lakh"].transform("median")
    ).fillna(df["price_lakh"].median())
    df["year"] = df["year"].fillna(2025)
    df["owners"] = df["owners"].fillna("Unknown")
    df = df.dropna(subset=["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"])
    log_step("6. missing values", n, len(df))

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["year"].astype(int)
    df["car_age"] = 2025 - df["year"]
    df["km_per_year"] = df["km_driven"] / df["car_age"].clip(lower=1)
    df["mileage_per_year"] = df["mileage_kmpl"] / df["car_age"].clip(lower=1)
    df["price_per_cc"] = df["price_lakh"] * 100_000 / df["engine_cc"].replace(0, pd.NA)
    df["price_per_cc"] = df["price_per_cc"].fillna(0)

    categorical = [
        "make", "body_type", "fuel", "transmission",
        "owners", "city", "seller_type"
    ]
    df = pd.get_dummies(df, columns=categorical, dtype=int)
    return df


if __name__ == "__main__":
    raw = pd.read_csv("used_car_listings.csv")
    clean = add_features(clean_listings(raw))
    clean.to_csv("used_car_listings_clean.csv", index=False)
