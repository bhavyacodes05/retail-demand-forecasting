# Retail Demand Forecasting

How many units should a retailer plan for next week? This project compares simple forecasts and gradient boosting for 20 products using [UCI Online Retail](https://doi.org/10.24432/C5BW33) transactions. Models are compared on earlier weeks, then tested on the final eight.

## What stood out

Gradient boosting had the lowest validation error. On the test weeks, its weighted absolute forecast error (WAPE) was 57.1%, versus 57.9% for a four-week average. But it underpredicted total units by 27.4%, compared with 3.0% for the average. For a first stocking pilot, I'd start with the four-week average and track how often it runs low.

The [stocking comparison](results/stocking_tradeoffs.csv) shows what changes when underforecasting is penalized more than overforecasting. These are what-if costs, not measured inventory costs. The data records sales, so it doesn't show demand lost to stockouts.

## Run it

Python 3.12, from PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe forecast.py
.\.venv\Scripts\python.exe -m unittest
```

The first run downloads the public dataset automatically. See the [case study](CASE_STUDY.md) for the method and [results](results/) for forecasts and metrics.
