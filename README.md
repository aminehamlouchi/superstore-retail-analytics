# Superstore Retail Analytics

Retail analytics project exploring how discount strategy affects profitability in a public Superstore transaction dataset.

## Highlights

- Cleaned 10,800 raw order rows into a 9,994-row analysis dataset.
- Measured a negative discount-to-profit relationship with a correlation of `-0.219`.
- Built regression and classification models for profit behavior.
- Compared Decision Tree and Random Forest classifiers; the best model reached `94.36%` accuracy.
- Exported charts, summary tables, and model metrics for review.

## Contents

- `Superstore_Retail_Analytics.ipynb` - full analysis notebook.
- `data/` - raw and cleaned Superstore CSV files.
- `figures/` - generated visualizations.
- `outputs/` - model metrics, summary CSVs, and `project_summary.json`.
- `scripts/` - notebook/report generation helpers.

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Superstore_Retail_Analytics.ipynb
```

## Takeaway

Discounts can increase order volume, but this dataset shows they often reduce profit margin. The analysis makes that tradeoff visible with exploratory charts and predictive modeling.
