"""
generate_data.py
----------------
Creates a realistic (simulated) monthly sales dataset for a retail company
with stores in four regions.

Why simulated data?
    Real company sales data is private. Simulating it lets us KNOW the true
    relationships, so we can check whether our model learns them correctly.
    (Tip for interviews: say this openly - it shows you understand the data.)

Run:
    python src/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_ROWS = 600

rng = np.random.default_rng(RANDOM_SEED)

# ---------- 1. Input features ----------
tv_spend = rng.uniform(5, 100, N_ROWS)            # TV advertising ($ thousands)
social_spend = rng.uniform(2, 60, N_ROWS)         # Social media ads ($ thousands)
radio_spend = rng.uniform(0, 40, N_ROWS)          # Radio ads ($ thousands)
avg_price = rng.uniform(15, 45, N_ROWS)           # Average product price ($)
discount_pct = rng.uniform(0, 30, N_ROWS)         # Discount offered (%)
store_count = rng.integers(5, 41, N_ROWS)         # Number of stores open that month
holiday_month = rng.binomial(1, 0.25, N_ROWS)     # 1 = holiday season month
region = rng.choice(["North", "South", "East", "West"], N_ROWS)

# ---------- 2. The "true" relationship (unknown to the model) ----------
region_effect = pd.Series(region).map(
    {"North": 0.0, "South": -15.0, "East": 20.0, "West": 10.0}
).to_numpy()

noise = rng.normal(0, 25, N_ROWS)  # random real-world variation

revenue = (
    80
    + 2.8 * tv_spend
    + 4.2 * social_spend
    + 1.1 * radio_spend
    - 3.5 * avg_price
    + 2.0 * discount_pct
    + 6.0 * store_count
    + 45.0 * holiday_month
    + region_effect
    + noise
)

df = pd.DataFrame(
    {
        "Month_ID": np.arange(1, N_ROWS + 1),
        "Region": region,
        "TV_Ad_Spend": tv_spend.round(2),
        "Social_Media_Spend": social_spend.round(2),
        "Radio_Ad_Spend": radio_spend.round(2),
        "Avg_Price": avg_price.round(2),
        "Discount_Pct": discount_pct.round(1),
        "Store_Count": store_count,
        "Holiday_Month": holiday_month,
        "Revenue": revenue.round(2),  # target ($ thousands)
    }
)

# ---------- 3. Add realistic "messiness" so we can practise cleaning ----------
# a) some missing values
for col in ["Radio_Ad_Spend", "Discount_Pct"]:
    missing_idx = rng.choice(N_ROWS, size=12, replace=False)
    df.loc[missing_idx, col] = np.nan

# b) a few duplicate rows
df = pd.concat([df, df.sample(8, random_state=RANDOM_SEED)], ignore_index=True)

out_path = Path(__file__).resolve().parents[1] / "data" / "sales_data.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
