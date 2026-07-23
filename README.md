# Rossmann Store Sales Forecasting

![Rossmann Store Sales Forecasting](visuals/social/rossmann-twitter-card.png)

Kaggle retail forecasting project for predicting daily sales across Rossmann stores. The work covers exploratory analysis, leakage-aware feature engineering, time-based validation, model comparison, error analysis, submission generation, and a standalone dashboard.

## Live Dashboard

[Open the interactive dashboard](https://marzi-dezfoulianrad.github.io/kaggle---Rossmann-Store-Sales/)

## Project Summary

- Dataset: Kaggle Rossmann Store Sales
- Training rows: 1,017,209
- Test rows: 41,088
- Stores: 1,115
- Training period: 2013-01-01 to 2015-07-31
- Test period: 2015-08-01 to 2015-09-17
- Validation window: July 2015
- Target: `Sales`, modeled with `log1p(Sales)`
- Metric: RMSPE
- Best validation RMSPE: 0.156174

## Workflow

1. Load and inspect train, test, store metadata, and sample submission files.
2. Analyze missing values, closed stores, sales distribution, calendar effects, promotions, holidays, and store metadata.
3. Build date, promotion, holiday, competition, and store-level features.
4. Exclude `Customers` because it is not available in the test set.
5. Use a time-based validation split with July 2015 as the holdout window.
6. Compare baseline and tree-based models using the same RMSPE function.
7. Generate final submission files and dashboard-ready exports.
8. Review validation errors by date, store, promotion, and store segment.

## Model Results

| Model | Train Rows | Validation Rows | RMSPE |
|---|---:|---:|---:|
| HistGradientBoosting + store-history features | 814,150 | 30,188 | 0.156174 |
| Ridge on log sales | 814,150 | 30,188 | 0.204135 |
| HistGradientBoosting | 814,150 | 30,188 | 0.247890 |
| Random Forest sampled | 150,000 | 30,188 | 0.274671 |

## Strongest Signals

Top permutation-importance signals from the best model:

- Store sales history
- Promo
- Day of week
- Store mean sales
- Store type
- Competition distance

Average promo lift in the analysis was about 38.8%.

## Repository Structure

```text
.
+-- rossman.ipynb
+-- dashboard.html
+-- environment.yml
+-- rossmann-store-sales/
|   +-- train.csv
|   +-- test.csv
|   +-- store.csv
|   +-- sample_submission.csv
+-- scripts/
|   +-- build_dashboard.py
|   +-- generate_social_images.py
+-- visuals/
|   +-- rossmann_dashboard_data.json
|   +-- rossmann_dashboard_payload.json
|   +-- social/
+-- submission_baseline_ridge.csv
+-- submission_hist_gbr_store_history.csv
```

## Reproduce

Create the environment:

```bash
conda env create -f environment.yml
conda activate rossmann-sales
```

Run the notebook:

```bash
jupyter lab rossman.ipynb
```

Rebuild the dashboard:

```bash
python scripts/build_dashboard.py
```

Regenerate social images:

```bash
python scripts/generate_social_images.py
```

## Outputs

- `submission_baseline_ridge.csv`: Ridge baseline submission
- `submission_hist_gbr_store_history.csv`: best sklearn submission
- `dashboard.html`: standalone analysis dashboard
- `visuals/social/rossmann-twitter-card.png`: X/Twitter post image
- `visuals/social/rossmann-linkedin-card.png`: LinkedIn post image

## Notes

Closed test stores are predicted as `0`. Missing Promo2 fields are structural when `Promo2 = 0`, so they are encoded rather than dropped. Validation is time-based because the Kaggle test period comes after the training period.
