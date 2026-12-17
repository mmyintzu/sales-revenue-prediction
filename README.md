# 📈 Sales Revenue Prediction Using Multiple Linear Regression

Predicting monthly retail revenue from advertising spend, pricing, discounts, store count, season and region — and turning the model into **clear business recommendations**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

---

## 🎯 Business Problem
A retail company wants to answer two questions:
1. **How much revenue will we make next month** for a given marketing and pricing plan?
2. **Which factors drive revenue**, and by how much?

## 📊 Results at a Glance

| Model | R² (test) | MAE ($k) | RMSE ($k) |
|---|---|---|---|
| Baseline (always predict the mean) | 0.00 | 114.3 | 138.9 |
| **Multiple Linear Regression** | **0.97** | **17.8** | **23.1** |

- Explains **~97 %** of revenue variation on unseen data
- Average error **~6× smaller** than the baseline
- 5-fold cross-validation R² = 0.96 (± 0.002) → stable, no overfitting
- All regression assumptions checked (linearity, constant variance, normal residuals, VIF ≈ 1)

![Actual vs Predicted](images/actual_vs_predicted.png)

## 💡 Key Business Insights

![Coefficients](images/coefficients.png)

| Factor | Effect on monthly revenue |
|---|---|
| Social media ads | **+$4.3k per $1k spent** — best ad channel |
| TV ads | +$2.8k per $1k spent |
| Radio ads | +$1.1k per $1k spent — weakest channel |
| Average price | −$3.5k per +$1 price |
| Discount | +$2.1k per +1 % discount |
| Each extra store | +$6.0k |
| Holiday month | +$48k |
| South region | −$39k vs East (reference region) |

**Recommendations:** shift budget from radio to social media, be cautious with price increases, prepare stock and staff for holiday months, and investigate why the South region underperforms.

## 🗂️ Dataset
600 months of retail sales data (+8 duplicate rows and some missing values added on purpose to practise data cleaning).

| Column | Description |
|---|---|
| `Region` | North / South / East / West |
| `TV_Ad_Spend`, `Social_Media_Spend`, `Radio_Ad_Spend` | Advertising spend ($ thousands) |
| `Avg_Price` | Average product price ($) |
| `Discount_Pct` | Average discount (%) |
| `Store_Count` | Number of stores open |
| `Holiday_Month` | 1 = holiday season |
| `Revenue` | **Target** — monthly revenue ($ thousands) |

> The data is **simulated** with `src/generate_data.py` because real company sales data is confidential. Because the true relationships are known, we can confirm that the model recovers them correctly.

## 🔬 Method
1. **Data cleaning** — removed duplicates; filled missing values with the median (inside the pipeline to avoid data leakage)
2. **Exploratory analysis** — distributions, correlation heatmap, scatter and box plots
3. **Feature engineering** — one-hot encoding of `Region` (dropping one category to avoid the dummy-variable trap)
4. **Modeling** — scikit-learn `Pipeline` → `LinearRegression`, 80/20 train-test split
5. **Evaluation** — R², MAE, RMSE, baseline comparison, 5-fold cross-validation
6. **Diagnostics** — residual plots, Q-Q plot, VIF, p-values with statsmodels
7. **Interpretation** — coefficients translated into business recommendations

The model equation:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$

## 📁 Project Structure
```
sales-revenue-prediction/
├── data/
│   └── sales_data.csv               # dataset
├── notebooks/
│   └── sales_revenue_prediction.ipynb  # full analysis (start here)
├── src/
│   ├── generate_data.py             # creates the dataset
│   ├── train.py                     # trains + evaluates + saves the model
│   └── predict.py                   # predicts revenue for a new plan
├── models/
│   └── sales_revenue_model.joblib   # saved trained model
├── images/                          # charts used in this README
├── requirements.txt
└── README.md
```

## ▶️ How to Run
```bash
git clone https://github.com/<your-username>/sales-revenue-prediction.git
cd sales-revenue-prediction
pip install -r requirements.txt

python src/generate_data.py   # (optional) recreate the dataset
python src/train.py           # train and evaluate the model
python src/predict.py         # predict revenue for an example plan

jupyter notebook notebooks/sales_revenue_prediction.ipynb   # full walkthrough
```

Example output of `predict.py`:
```
Predicted revenue: $511.19 thousand
```

## 🚧 Limitations & Future Work
- Real company data would be needed before making real business decisions
- Linear model assumes constant returns on ad spend — add log/polynomial features for diminishing returns
- Compare with Ridge, Lasso, Random Forest and Gradient Boosting
- Add time-series features (trend, month-of-year)
- Build a **Streamlit** app so managers can test budgets interactively

## 👤 Author
**Your Name** — aspiring Data Scientist / ML Engineer
[LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username) · your.email@example.com
