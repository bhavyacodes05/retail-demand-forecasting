"""One-week-ahead UK retail sales forecasts; run with Python 3.11+."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from stocking import compare_policies

DATA_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
USE_COLS = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "Country"]
START_WEEK = pd.Timestamp("2010-12-06")
END_WEEK = pd.Timestamp("2011-11-28")
HOLDOUT_START = pd.Timestamp("2011-10-10")
FOLDS = [("2011-06-06", "2011-07-04"), ("2011-07-18", "2011-08-15"),
         ("2011-09-12", "2011-10-10")]
COHORT_CUTOFF = pd.Timestamp(FOLDS[0][0])
FEATURES = ["sku_id", "week_index", "lag_1", "lag_2", "lag_4", "mean_4", "mean_8", "std_8"]
BASELINES = ("last_week", "four_week_repeat", "mean_4")
LEARNED = {"histgb_small": (7, 16), "histgb_larger": (15, 12)}


def acquire(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "online-retail.zip"
    if not path.exists():
        part = path.with_suffix(".part")
        try:
            request = urllib.request.Request(DATA_URL, headers={"User-Agent": "RetailForecastProject/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as file:
                shutil.copyfileobj(response, file)
            if file_hash(part) != DATA_SHA256:
                raise ValueError("Official archive differs from the evaluated copy; review the new source before using --source")
            with zipfile.ZipFile(part) as z:
                if not any(n.lower().endswith(".xlsx") for n in z.namelist()):
                    raise ValueError("UCI archive does not include an Excel workbook")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    if file_hash(path) != DATA_SHA256:
        raise ValueError("Cached archive differs from the evaluated copy; review it before using --source")
    return path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_transactions(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        source = path
    else:
        with zipfile.ZipFile(path) as z:
            name, = [n for n in z.namelist() if n.lower().endswith(".xlsx") and not n.startswith("__MACOSX")]
            source = io.BytesIO(z.read(name))
    return pd.read_excel(source, usecols=USE_COLS, dtype={"InvoiceNo": str, "StockCode": str})


def make_panel(raw: pd.DataFrame, top_n: int = 20) -> tuple[pd.DataFrame, dict]:
    """Select the cohort from history strictly before the first validation fold."""
    tx = raw.copy()
    tx["StockCode"] = tx["StockCode"].astype("string").str.strip().str.upper()
    dates = pd.to_datetime(tx["InvoiceDate"], errors="coerce")
    tx["week"] = dates.dt.normalize() - pd.to_timedelta(dates.dt.dayofweek, unit="D")
    mask = (
        dates.notna() & tx["week"].between(START_WEEK, END_WEEK)
        & tx["Country"].eq("United Kingdom")
        & ~tx["InvoiceNo"].astype("string").str.upper().str.startswith("C", na=True)
        & tx["StockCode"].str.fullmatch(r"\d{5}[A-Z]?", na=False)
        & tx["Quantity"].gt(0) & tx["UnitPrice"].gt(0)
    )
    tx = tx.loc[mask]
    sales = tx.groupby(["StockCode", "week"], sort=True)["Quantity"].sum()
    history = sales[sales.index.get_level_values("week") < COHORT_CUTOFF]
    ranking = history.groupby(level="StockCode").agg(["sum", "size"]).reset_index()
    ranking = ranking[ranking["size"].ge(16)].sort_values(["sum", "StockCode"], ascending=[False, True])
    skus = ranking.head(top_n)["StockCode"].tolist()
    if len(skus) < top_n:
        raise ValueError("Not enough eligible training-history SKUs")
    weeks = pd.date_range(START_WEEK, END_WEEK, freq="W-MON")
    rows = pd.MultiIndex.from_product([skus, weeks], names=["StockCode", "week"])
    panel = sales.reindex(rows, fill_value=0).rename("units").reset_index()
    counts = {"raw_invoice_lines": len(raw), "eligible_invoice_lines": len(tx),
              "cohort_invoice_lines": int(tx["StockCode"].isin(skus).sum()),
              "cohort_skus": len(skus), "complete_weeks": len(weeks)}
    return panel, counts


def features(panel: pd.DataFrame) -> pd.DataFrame:
    f = panel.sort_values(["StockCode", "week"]).copy()
    f["sku_id"] = pd.Categorical(f["StockCode"], categories=sorted(f["StockCode"].unique())).codes
    f["week_index"] = (f["week"] - START_WEEK).dt.days // 7
    group = f.groupby("StockCode", sort=False)["units"]
    for lag in (1, 2, 4):
        f[f"lag_{lag}"] = group.shift(lag)
    for n in (4, 8):
        f[f"mean_{n}"] = group.transform(lambda x: x.shift(1).rolling(n).mean())
    f["std_8"] = group.transform(lambda x: x.shift(1).rolling(8).std())
    return f.dropna(subset=FEATURES).reset_index(drop=True)


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    if name in BASELINES:
        col = dict(zip(BASELINES, ("lag_1", "lag_4", "mean_4")))[name]
        return future[col].to_numpy()
    leaves, leaf_rows = LEARNED[name]
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=100, learning_rate=0.07,
        max_leaf_nodes=leaves, min_samples_leaf=leaf_rows,
        categorical_features=[0], random_state=42, early_stopping=False,
    )
    # Fit on log1p counts to reduce domination by occasional bulk orders.
    with threadpool_limits(limits=1):
        model.fit(train[FEATURES], np.log1p(train["units"]))
        return np.maximum(np.expm1(model.predict(future[FEATURES])), 0)


def scores(actual, forecast) -> dict:
    yp = np.asarray(forecast, dtype=float)
    y = np.asarray(actual, dtype=float)
    errors = np.abs(y - yp)
    total = np.abs(y).sum()
    return {"mae_units": float(errors.mean()), "wape_pct": float(100 * errors.sum() / total) if total else None,
            "signed_bias_pct": float(100 * (yp-y).sum() / total) if total else None,
            "actual_units": int(y.sum()), "rows": int(len(y))}


def validation(f: pd.DataFrame, name: str) -> pd.DataFrame:
    blocks = []
    for start, stop in FOLDS:
        past = f[f["week"] < pd.Timestamp(start)]
        val = f[f["week"].ge(pd.Timestamp(start)) & f["week"].lt(pd.Timestamp(stop))]
        cols = ["week", "StockCode", "units"]
        blocks.append(val[cols].assign(predicted_units=predict(name, past, val), fold_start=start))
    return pd.concat(blocks, ignore_index=True)


def replenish(oof: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Illustrate a one-week order-up-to target, not a simulated policy."""
    residual = oof["units"] - oof["predicted_units"]
    buffer = residual.groupby(oof["StockCode"]).quantile(0.90).clip(lower=0)
    plan = predicted[["week", "StockCode", "predicted_units"]].copy()
    plan["buffer_units"] = plan["StockCode"].map(buffer)
    plan["order_up_to_units"] = np.ceil(plan["predicted_units"] + plan["buffer_units"]).astype(int)
    return plan


def run(source: Path, output: Path) -> dict:
    raw = load_transactions(source)
    panel, counts = make_panel(raw)
    f = features(panel)
    names = (*BASELINES, *LEARNED)
    oof = {name: validation(f, name) for name in names}
    cv = {name: scores(frame["units"], frame["predicted_units"]) for name, frame in oof.items()}
    champion = min(names, key=lambda name: cv[name]["wape_pct"])
    best_learned = min(LEARNED, key=lambda name: cv[name]["wape_pct"])
    past = f[f["week"] < HOLDOUT_START]
    held = f[f["week"] >= HOLDOUT_START]
    predictions = {name: predict(name, past, held) for name in names}
    held_scores = {name: scores(held["units"], yp) for name, yp in predictions.items()}
    forecast = held[["week", "StockCode", "units"]].copy()
    for name, yp in predictions.items():
        forecast[name] = yp
    plan = replenish(oof[champion], forecast[["week", "StockCode", champion]].rename(columns={champion: "predicted_units"}))
    # Ship no row-level original transactions or customer identifiers.
    output.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(output / "holdout_predictions.csv", index=False, float_format="%.3f")
    plan.to_csv(output / "inventory_plan.csv", index=False, float_format="%.3f")
    compare_policies(oof, forecast).to_csv(
        output / "stocking_tradeoffs.csv", index=False, float_format="%.3f",
    )
    report = {
        "counts": counts,
        "source_sha256": file_hash(source),
        "cohort_discovery_ends_exclusive": str(COHORT_CUTOFF.date()),
        "holdout_first_week": str(HOLDOUT_START.date()), "holdout_last_week": str(END_WEEK.date()),
        "cv_champion": champion, "cv_best_learned": best_learned,
        "validation": cv, "holdout": held_scores,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Local official UCI ZIP or workbook; omit to download")
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    print(json.dumps(run(args.source or acquire(args.cache), args.output), indent=2))


if __name__ == "__main__":
    main()
