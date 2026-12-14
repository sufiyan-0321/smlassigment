"""
Session3.py — Complete Assignment Solutions (Questions 1 to 4)
Used Two-Wheeler Preprocessing Pipeline
"""

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# QUESTION 4:
# Generate 400 used two-wheeler listings in a notebook named
# 'bike_preprocessing.ipynb' with brand (5 brands), fuel (Petrol or Electric),
# city (4 Gujarat cities), condition_grade (Poor, Fair, Good or Excellent),
# age_years (1 to 12), km_driven and price_inr, using np.random.seed(42).
# Add 8 listings with km_driven above 250000, then blank out about 8% of
# km_driven, 5% of age_years, 10% of condition_grade and 4% of brand.
# Save as 'bike_listings_raw.csv'.
# ==============================================================================
print("=" * 70)
print("QUESTION 4: Generate 400 Two-Wheeler Listings -> 'bike_listings_raw.csv'")
print("=" * 70)

np.random.seed(42)

n_rows = 400
brands = ["Honda", "Hero", "Bajaj", "TVS", "Suzuki"]
fuels = ["Petrol", "Electric"]
cities = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]
grades = ["Poor", "Fair", "Good", "Excellent"]

brand_col = np.random.choice(brands, size=n_rows)
fuel_col = np.random.choice(fuels, size=n_rows, p=[0.82, 0.18])
city_col = np.random.choice(cities, size=n_rows)
condition_col = np.random.choice(grades, size=n_rows, p=[0.12, 0.28, 0.40, 0.20])
age_col = np.random.randint(1, 13, size=n_rows).astype(float)
km_col = np.random.randint(1500, 85000, size=n_rows).astype(float)

# Add 8 listings with km_driven > 250000
outlier_idx = np.random.choice(n_rows, size=8, replace=False)
km_col[outlier_idx] = np.random.randint(255000, 420000, size=8).astype(float)

# Realistic price_inr derived from features + noise
grade_bonus = pd.Series(condition_col).map({
    "Poor": -8000,
    "Fair": 0,
    "Good": 9000,
    "Excellent": 18000,
}).to_numpy()
fuel_bonus = np.where(fuel_col == "Electric", 14000, 0)
noise = np.random.normal(0, 4000, size=n_rows)

price_col = np.round(
    np.clip(95000 - 4800 * age_col - 0.12 * np.minimum(km_col, 120000) + grade_bonus + fuel_bonus + noise, 15000, 180000),
    -2
)

raw_df = pd.DataFrame({
    "brand": brand_col,
    "fuel": fuel_col,
    "city": city_col,
    "condition_grade": condition_col,
    "age_years": age_col,
    "km_driven": km_col,
    "price_inr": price_col,
})

# Blank out ~8% km_driven, ~5% age_years, ~10% condition_grade, ~4% brand
for col, frac in [("km_driven", 0.08), ("age_years", 0.05), ("condition_grade", 0.10), ("brand", 0.04)]:
    missing_idx = np.random.choice(n_rows, size=int(round(frac * n_rows)), replace=False)
    raw_df.loc[missing_idx, col] = np.nan

raw_csv_path = os.path.join(BASE_DIR, "bike_listings_raw.csv")
raw_df.to_csv(raw_csv_path, index=False)

print(f"Saved {len(raw_df)} listings to 'bike_listings_raw.csv'")
print("Listings with km_driven > 250000 (before/after blanking):", int((raw_df["km_driven"] > 250000).sum()))
print("Missing values per column:\n", raw_df.isna().sum().to_string())


# ==============================================================================
# QUESTION 1:
# Split the raw data 80/20 with random_state=42, then impute using SimpleImputer:
# median for km_driven, mean for age_years, most_frequent for brand and constant
# 'Unknown' for condition_grade, fitted on the training rows only. Print the
# row count left by dropna() against the 320 imputed training rows.
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 1: 80/20 Split & SimpleImputer (Train Only) vs dropna()")
print("=" * 70)

train_raw, test_raw = train_test_split(raw_df, test_size=0.2, random_state=42)
train_imputed = train_raw.copy()
test_imputed = test_raw.copy()

imp_km = SimpleImputer(strategy="median")
imp_age = SimpleImputer(strategy="mean")
imp_brand = SimpleImputer(strategy="most_frequent")
imp_cond = SimpleImputer(strategy="constant", fill_value="Unknown")

train_imputed[["km_driven"]] = imp_km.fit_transform(train_raw[["km_driven"]])
test_imputed[["km_driven"]] = imp_km.transform(test_raw[["km_driven"]])

train_imputed[["age_years"]] = imp_age.fit_transform(train_raw[["age_years"]])
test_imputed[["age_years"]] = imp_age.transform(test_raw[["age_years"]])

train_imputed[["brand"]] = imp_brand.fit_transform(train_raw[["brand"]])
test_imputed[["brand"]] = imp_brand.transform(test_raw[["brand"]])

train_imputed[["condition_grade"]] = imp_cond.fit_transform(train_raw[["condition_grade"]])
test_imputed[["condition_grade"]] = imp_cond.transform(test_raw[["condition_grade"]])

print(f"Total raw rows before dropna()    : {len(raw_df)}")
print(f"Rows left by raw_df.dropna()      : {len(raw_df.dropna())}")
print(f"Train rows left by train.dropna() : {len(train_raw.dropna())} (out of {len(train_raw)})")
print(f"Imputed training rows             : {len(train_imputed)} (missing: {int(train_imputed.isna().sum().sum())})")


# ==============================================================================
# QUESTION 2:
# Encode the imputed training columns: OrdinalEncoder with an explicit category
# order for condition_grade (Unknown, Poor, Fair, Good, Excellent), and
# OneHotEncoder(handle_unknown='ignore') for brand, fuel and city. Create a
# 3-class price_band target with pd.qcut, encode it with LabelEncoder, and
# print classes_. Save the result as 'bike_encoded_train.csv'.
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 2: OrdinalEncoder, OneHotEncoder, qcut + LabelEncoder")
print("=" * 70)

ord_encoder = OrdinalEncoder(categories=[["Unknown", "Poor", "Fair", "Good", "Excellent"]])
cond_encoded = ord_encoder.fit_transform(train_imputed[["condition_grade"]])

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe_cols = ["brand", "fuel", "city"]
ohe_encoded = ohe.fit_transform(train_imputed[ohe_cols])
ohe_feature_names = ohe.get_feature_names_out(ohe_cols)

encoded_train_df = pd.DataFrame({
    "age_years": train_imputed["age_years"].to_numpy(),
    "km_driven": train_imputed["km_driven"].to_numpy(),
    "condition_grade_ord": cond_encoded.ravel(),
})
for idx, col_name in enumerate(ohe_feature_names):
    encoded_train_df[col_name] = ohe_encoded[:, idx]

# 3-class price_band target with pd.qcut + LabelEncoder
price_band_labels, qcut_bins = pd.qcut(
    train_imputed["price_inr"], q=3, labels=["Low", "Medium", "High"], retbins=True
)
le = LabelEncoder()
encoded_train_df["price_inr"] = train_imputed["price_inr"].to_numpy()
encoded_train_df["price_band"] = le.fit_transform(price_band_labels)

print("LabelEncoder classes_:", le.classes_)
encoded_train_path = os.path.join(BASE_DIR, "bike_encoded_train.csv")
encoded_train_df.to_csv(encoded_train_path, index=False)
print(f"Saved encoded training data to 'bike_encoded_train.csv' (shape={encoded_train_df.shape})")


# ==============================================================================
# QUESTION 3:
# Combine everything into one ColumnTransformer that imputes and encodes the
# numeric and categorical columns together. Fit it on the training rows,
# transform both sets, and save 'bike_prep_train.csv' and 'bike_prep_test.csv',
# each with price_inr and price_band kept. Check that neither file has a
# missing value.
# ==============================================================================
print("\n" + "=" * 70)
print("QUESTION 3: Unified ColumnTransformer -> 'bike_prep_train.csv' & 'bike_prep_test.csv'")
print("=" * 70)

km_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
age_pipe = Pipeline([("imputer", SimpleImputer(strategy="mean"))])
cond_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("encoder", OrdinalEncoder(categories=[["Unknown", "Poor", "Fair", "Good", "Excellent"]])),
])
nom_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("km", km_pipe, ["km_driven"]),
        ("age", age_pipe, ["age_years"]),
        ("cond", cond_pipe, ["condition_grade"]),
        ("nom", nom_pipe, ["brand", "fuel", "city"]),
    ]
)

feature_cols = ["km_driven", "age_years", "condition_grade", "brand", "fuel", "city"]
X_train_prep = preprocessor.fit_transform(train_raw[feature_cols])
X_test_prep = preprocessor.transform(test_raw[feature_cols])

prep_col_names = list(preprocessor.get_feature_names_out())

prep_train_df = pd.DataFrame(X_train_prep, columns=prep_col_names)
prep_test_df = pd.DataFrame(X_test_prep, columns=prep_col_names)

# Apply training qcut bins cleanly to both train & test (expanding outer bounds to -inf/+inf)
safe_bins = qcut_bins.copy()
safe_bins[0] = -np.inf
safe_bins[-1] = np.inf

train_bands = pd.cut(train_raw["price_inr"], bins=safe_bins, labels=["Low", "Medium", "High"])
test_bands = pd.cut(test_raw["price_inr"], bins=safe_bins, labels=["Low", "Medium", "High"])

prep_train_df["price_inr"] = train_raw["price_inr"].to_numpy()
prep_train_df["price_band"] = le.transform(train_bands)

prep_test_df["price_inr"] = test_raw["price_inr"].to_numpy()
prep_test_df["price_band"] = le.transform(test_bands)

prep_train_path = os.path.join(BASE_DIR, "bike_prep_train.csv")
prep_test_path = os.path.join(BASE_DIR, "bike_prep_test.csv")

prep_train_df.to_csv(prep_train_path, index=False)
prep_test_df.to_csv(prep_test_path, index=False)

train_missing = int(pd.read_csv(prep_train_path).isna().sum().sum())
test_missing = int(pd.read_csv(prep_test_path).isna().sum().sum())

assert train_missing == 0 and test_missing == 0, "Unexpected missing values!"
print(f"Saved 'bike_prep_train.csv' | shape={prep_train_df.shape} | missing values={train_missing}")
print(f"Saved 'bike_prep_test.csv'  | shape={prep_test_df.shape} | missing values={test_missing}")
print("Verification: Neither preprocessed file has any missing values.")
