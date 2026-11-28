"""Train and compare Decision Tree, Random Forest, KNN and SVR models."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "crop_yield.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Production is deliberately excluded because it is an outcome and can leak target information.
FEATURES = ["Crop", "Crop_Year", "Season", "State", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
TARGET = "Yield"
CAT = ["Crop", "Season", "State"]
NUM = ["Crop_Year", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset missing. Run: python src/download_data.py")
    df = pd.read_csv(DATA_PATH)
    # Standardize column names and trim category strings.
    df.columns = [str(c).strip() for c in df.columns]
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}. Check dataset version.")
    df = df[required].copy()
    for c in CAT:
        df[c] = df[c].astype(str).str.strip()
    for c in NUM + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
    df = df[df[TARGET] >= 0]
    # Remove rows with invalid/non-positive cultivated area where available.
    df = df[df["Area"].fillna(0) > 0]
    return df


def make_pipeline(model):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)])
    reg = Pipeline([("prep", prep), ("model", model)])
    # Log transform target to reduce skew, while returning predictions in original yield units.
    return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)



def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=18, min_samples_leaf=2),
        "Random Forest": RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1, min_samples_leaf=2),
        "KNN": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "SVR": SVR(kernel="rbf", C=10, epsilon=0.1),
    }
    results, fitted = [], {}
    for name, model in models.items():
        pipe = make_pipeline(model)
        pipe.fit(X_train, y_train)
        pred = np.maximum(0, pipe.predict(X_test))
        results.append({"Model": name, "R2": r2_score(y_test, pred),
                       "MAE": mean_absolute_error(y_test, pred),
                       "RMSE": mean_squared_error(y_test, pred) ** 0.5})
        fitted[name] = pipe
        print(f"{name}: R2={results[-1]['R2']:.4f}, MAE={results[-1]['MAE']:.4f}, RMSE={results[-1]['RMSE']:.4f}")
    metrics = pd.DataFrame(results).sort_values("R2", ascending=False)
    metrics.to_csv(MODEL_DIR / "model_metrics.csv", index=False)
    best_name = metrics.iloc[0]["Model"]
    joblib.dump(fitted[best_name], MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "features": FEATURES, "target": TARGET,
                   "target_unit_note": "Dataset yield unit is dataset-defined; verify source metadata before interpreting."}, f, indent=2)
    plt.figure(figsize=(8, 4.5))
    plt.bar(metrics["Model"], metrics["R2"])
    plt.title("Model Comparison (R² Score)")
    plt.ylabel("R² Score")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "model_comparison.png", dpi=160)
    plt.close()
    print(f"\nBest model: {best_name}. Saved model and metrics under models/.")

if __name__ == "__main__":
    main()
