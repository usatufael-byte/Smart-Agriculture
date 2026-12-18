
import pandas as pd
from pathlib import Path

# ফাইলের অবস্থান
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Crop_recommendation.csv"

CLEAN_FILE = BASE_DIR / "Crop_recommendation_cleaned.csv"
REVIEW_FILE = BASE_DIR / "Crop_recommendation_review.csv"

# Dataset Load
if not INPUT_FILE.exists():
    print("ERROR: Crop_recommendation.csv file not found!")
    raise SystemExit

df = pd.read_csv(INPUT_FILE)

print("\n========== ORIGINAL DATASET ==========")
print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))

# প্রয়োজনীয় Column
features = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

if not all(col in df.columns for col in features):
    print("ERROR: Required columns are missing!")
    raise SystemExit

# Numeric values যাচাই
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# প্রতিটি Row-এর সমস্যা শনাক্ত
reasons = pd.Series("", index=df.index, dtype="object")

def add_reason(condition, message):
    global reasons
    reasons.loc[condition] = reasons.loc[condition].apply(
        lambda old: old + "; " + message if old else message
    )

# Missing / Invalid values
add_reason(df[features].isna().any(axis=1), "Missing or non-numeric value")

# Nitrogen, Phosphorus, Potassium negative হতে পারবে না
for col in ["N", "P", "K"]:
    add_reason(df[col] < 0, f"Negative {col} value")

# Humidity অবশ্যই 0 থেকে 100-এর মধ্যে
add_reason(
    (df["humidity"] < 0) | (df["humidity"] > 100),
    "Humidity outside 0-100"
)

# pH অবশ্যই 0 থেকে 14-এর মধ্যে
add_reason(
    (df["ph"] < 0) | (df["ph"] > 14),
    "pH outside 0-14"
)

# Rainfall negative হতে পারবে না
add_reason(df["rainfall"] < 0, "Negative rainfall")

# Crop label খালি থাকতে পারবে না
add_reason(
    df["label"].isna() | (df["label"].astype(str).str.strip() == ""),
    "Missing crop label"
)

# Duplicate শনাক্ত
add_reason(df.duplicated(keep="first"), "Duplicate row")

# সমস্যা আছে এমন Row আলাদা করা
invalid_mask = reasons != ""

review_df = df.loc[invalid_mask].copy()
review_df.insert(0, "original_row", review_df.index + 2)
review_df["issue"] = reasons.loc[invalid_mask]

# Clean Dataset
clean_df = df.loc[~invalid_mask].copy()

# নতুন CSV ফাইল তৈরি
clean_df.to_csv(CLEAN_FILE, index=False)
review_df.to_csv(REVIEW_FILE, index=False)

# Final Report
print("\n========== CLEANING REPORT ==========")
print("Original Rows:", len(df))
print("Rows Removed for Review:", len(review_df))
print("Cleaned Rows:", len(clean_df))
print("Missing Values Remaining:", clean_df.isna().sum().sum())
print("Duplicate Rows Remaining:", clean_df.duplicated().sum())
print("Crop Classes Remaining:", clean_df["label"].nunique())

print("\nCrop-wise Sample Count:")
print(clean_df["label"].value_counts().sort_index())

print("\n========== FILES CREATED ==========")
print("Clean Dataset:", CLEAN_FILE.name)
print("Review Dataset:", REVIEW_FILE.name)

print("\nDataset Cleaning Completed Successfully!")
