"""Train the used-car price model and save it (plus dropdown options) for the app.

Usage:  python train.py
Outputs: model.joblib, options.json, metrics.json
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

CSV = "car details v4.csv"
RANDOM_STATE = 42

df = pd.read_csv(CSV)

# --- Cleaning: pull the number out of "1198 cc", "87 bhp @ 6000 rpm", ... ---
df["Engine"] = df["Engine"].astype(str).str.extract(r"(\d+)")[0].astype(float)
df["Max Power"] = df["Max Power"].astype(str).str.extract(r"([\d.]+)")[0].astype(float)
df["Max Torque"] = df["Max Torque"].astype(str).str.extract(r"([\d.]+)")[0].astype(float)

# --- Dropdown options for the app (built from the full cleaned data) ---
cat_cols_all = ["Make", "Fuel Type", "Transmission", "Location", "Color",
                "Owner", "Seller Type", "Drivetrain"]
options = {c: sorted(df[c].dropna().unique().tolist()) for c in cat_cols_all}
options["Models by Make"] = {
    mk: sorted(g["Model"].dropna().unique().tolist()) for mk, g in df.groupby("Make")
}
num_cols_all = ["Year", "Kilometer", "Engine", "Max Power", "Max Torque", "Length",
                "Width", "Height", "Seating Capacity", "Fuel Tank Capacity"]
options["numeric_ranges"] = {
    c: {"min": float(df[c].min()), "max": float(df[c].max()),
        "median": float(df[c].median())}
    for c in num_cols_all
}
# Typical specs per Model, used to pre-fill the engine/size fields in the app
spec_cols = ["Engine", "Max Power", "Max Torque", "Length", "Width", "Height",
             "Seating Capacity", "Fuel Tank Capacity"]
options["Model specs"] = {
    m: {c: (None if pd.isna(v) else float(v)) for c, v in row.items()}
    for m, row in df.groupby("Model")[spec_cols].median().iterrows()
}
options["Model defaults"] = {
    m: {c: g[c].mode().iloc[0] for c in ["Fuel Type", "Transmission", "Drivetrain"]
        if g[c].notna().any()}
    for m, g in df.groupby("Model")
}

# --- Model matrix ---
X = df.drop("Price", axis=1)
y = np.log1p(df["Price"])
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)


def make_preprocessor():
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # drop="if_binary" avoids collinearity on 2-class columns; rare categories
        # (e.g. unusual Models) are grouped instead of creating hundreds of columns.
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=3, drop="if_binary",
                                  sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, numeric_features),
                              ("cat", cat, categorical_features)])


candidates = {
    "Ridge": Ridge(alpha=3.0),
    "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE,
                                          n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05,
                                                  max_depth=3, subsample=0.8,
                                                  random_state=RANDOM_STATE),
}

results = {}
fitted = {}
for name, est in candidates.items():
    pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", est)])
    pipe.fit(X_train, y_train)
    pred = np.expm1(pipe.predict(X_test))
    actual = np.expm1(y_test)
    results[name] = {
        "R2_log": float(r2_score(y_test, pipe.predict(X_test))),
        "R2_price": float(r2_score(actual, pred)),
        "MAE_price": float(mean_absolute_error(actual, pred)),
        "MAPE_pct": float(np.mean(np.abs(pred - actual) / actual) * 100),
    }
    fitted[name] = pipe
    print(f"{name:17s} R2(log)={results[name]['R2_log']:.4f}  "
          f"R2(price)={results[name]['R2_price']:.4f}  "
          f"MAE=Rs {results[name]['MAE_price']:,.0f}  "
          f"MAPE={results[name]['MAPE_pct']:.1f}%")

best = max(results, key=lambda k: results[k]["R2_log"])
print("Best model:", best)

# Refit best on ALL data for the deployed model
final = Pipeline([("preprocessor", make_preprocessor()),
                  ("model", candidates[best].__class__(**candidates[best].get_params()))])
final.fit(X, y)

joblib.dump(final, "model.joblib")
with open("options.json", "w") as f:
    json.dump(options, f, indent=1)
with open("metrics.json", "w") as f:
    json.dump({"best": best, "results": results, "n_rows": int(len(df))}, f, indent=1)
print("Saved model.joblib, options.json, metrics.json")
