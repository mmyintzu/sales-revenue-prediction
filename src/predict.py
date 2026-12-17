"""
predict.py
----------
Use the saved model to predict revenue for a new month.

Run (after train.py):
    python src/predict.py
"""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "sales_revenue_model.joblib"


def predict_revenue(**inputs) -> float:
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([inputs])
    return float(model.predict(row)[0])


if __name__ == "__main__":
    plan = dict(
        Region="East",
        TV_Ad_Spend=60.0,         # $ thousands
        Social_Media_Spend=30.0,  # $ thousands
        Radio_Ad_Spend=15.0,      # $ thousands
        Avg_Price=25.0,           # $
        Discount_Pct=10.0,        # %
        Store_Count=20,
        Holiday_Month=1,
    )
    print("Marketing plan:", plan)
    print(f"Predicted revenue: ${predict_revenue(**plan):,.2f} thousand")
