# Retail SKU Forecasting and Replenishment

**Decision:** How many units of each priority SKU should a retail team plan for next week? This portfolio prototype predicts weekly UK unit sales and translates uncertainty into a transparent order-up-to target for review. It uses public data from another retailer, not Amazon data.

## Reproduce on Windows

Install Python 3.12. Open PowerShell in this folder and run:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest -v
    .\.venv\Scripts\python.exe forecast.py

On macOS/Linux replace the first command with `python3.12 -m venv .venv` and use `.venv/bin/python` thereafter. No API key or paid service is required. The first normal run caches UCI's 22.6 MiB ZIP under `data/`; Excel parsing can take a minute. If network access is blocked, download the ZIP from the source below and run the same command with `--source "C:/path/to/online+retail.zip"`. An extracted `Online Retail.xlsx` also works. Automatic downloads and cache loads verify the official archive SHA-256. This project ships no raw transactions or customer identifiers.

## Data and evaluation

- **Source:** Daqing Chen (2015), [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine Learning Repository, [DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source contains 541,909 invoice lines from one UK non-store retailer; it includes wholesale buyers.
- **Target:** Positive units sold, grouped by product code and complete Monday–Sunday week. Keep UK invoices, exclude cancellations, nonpositive quantity/price, and nonmerchandise-style product codes with a documented regex. This is gross observed sales, not net revenue, returns-adjusted sales or unconstrained demand. A missing SKU/week becomes zero observed sales, not proof of availability or no demand.
- **Cohort:** Freeze the top 20 SKUs by units among SKUs with sales in at least 16 weeks strictly before June 6, 2011. This avoids selecting with validation or test data, and deliberately excludes cold-start products.
- **Features and models:** Use only prior sales for lags and rolling summaries, plus product identity and an elapsed-week index. Compare last-week repeat, four-week repeat (a short-cycle proxy, not an annual seasonal baseline), trailing four-week mean and two histogram gradient boosting sizes. No year-over-year baseline is possible with one complete year and an eight-week holdout.
- **Selection:** Expanding-history validation, using three nonoverlapping four-week blocks beginning June 6, July 18 and September 12, 2011. Choose the lowest pooled WAPE across the 240 SKU-week predictions. Freeze the choice and model fit before October 10. For eight subsequent weeks, forecast one week at a time, using earlier actuals only after they become available; this is not an eight-week forecast made in October.
- **Metrics:** WAPE = sum of absolute errors / sum of observed units; MAE is the mean absolute error in units per SKU/week. Signed bias is total predicted minus observed units divided by observed units. Positive bias means overprediction. The output also reports data-filtering counts and the source hash.

## Results and recommended action

See [case study](CASE_STUDY.md) and the reproduced [metrics](results/metrics.json). The [holdout forecasts](results/holdout_predictions.csv) compare every candidate for each SKU-week; the [inventory illustration](results/inventory_plan.csv) uses the validation-selected model. Round its forecast plus a nonnegative per-SKU 90th percentile of past underprediction residuals up to the next unit. Actual order quantity would subtract inventory position and honor lead times, pack sizes and available budget. This illustration is not a guaranteed 90% service level, production deployment, live sales forecast or evidence that the policy reduces stockouts. Twelve calibration residuals per SKU are sparse; use pooled or quantile forecasts and a genuine stock/lead-time pilot before operational use.

## Make it your own

Before including the project on a résumé, reproduce it and explain one design choice. Then try a concrete extension: compare a simple pooled buffer versus the per-SKU buffer, keeping the holdout untouched until the choice is locked (or collect a new test period). Explain why lower forecast error and fewer stockouts are different goals.
