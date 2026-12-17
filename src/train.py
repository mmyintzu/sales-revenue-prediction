"""
train.py
--------
End-to-end training pipeline for the Sales Revenue Prediction model.

Steps:
    1. Load data
    2. Clean data (duplicates, missing values)
    3. Split into train / test sets
    4. Build a pipeline: impute -> one-hot encode -> Linear Regression
    5. Evaluate (R2, MAE, RMSE) and compare with a simple baseline
    6. Save the trained model to models/

Run:
    python src/train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sales_data.csv"
MODEL_PATH = ROOT / "models" / "sales_revenue_model.joblib"

TARGET = "Revenue"
NUMERIC_FEATURES = [
    "TV_Ad_Spend",
    "Social_Media_Spend",
    "Radio_Ad_Spend",
    "Avg_Price",
    "Discount_Pct",
    "Store_Count",
    "Holiday_Month",
]
CATEGORICAL_FEATURES = ["Region"]


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load the CSV and remove duplicate rows."""
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    return df


def build_pipeline() -> Pipeline:
    """Preprocessing + Linear Regression in one object (prevents data leakage)."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = OneHotEncoder(drop="first", handle_unknown="ignore")

    preprocess = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", LinearRegression())])


def evaluate(y_true, y_pred) -> dict:
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def main() -> None:
    df = load_and_clean(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Baseline: always predict the average revenue
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    base_scores = evaluate(y_test, baseline.predict(X_test))

    # Multiple Linear Regression
    pipe = build_pipeline().fit(X_train, y_train)
    test_scores = evaluate(y_test, pipe.predict(X_test))
    cv_r2 = cross_val_score(build_pipeline(), X_train, y_train, cv=5, scoring="r2")

    print("=" * 50)
    print(f"{'Metric':<8}{'Baseline':>14}{'Linear Reg.':>14}")
    for m in ["R2", "MAE", "RMSE"]:
        print(f"{m:<8}{base_scores[m]:>14.3f}{test_scores[m]:>14.3f}")
    print(f"5-fold CV R2 on training set: {cv_r2.mean():.3f} (+/- {cv_r2.std():.3f})")
    print("=" * 50)

    # Show learned equation
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__")[1] for n in names]
    model = pipe.named_steps["model"]
    print(f"Intercept: {model.intercept_:.2f}")
    for n, c in zip(names, model.coef_):
        print(f"  {n:<22} {c:+.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
