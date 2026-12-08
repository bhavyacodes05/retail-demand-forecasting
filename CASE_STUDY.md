# When the more accurate forecast runs low

**Question.** Could a one-week sales forecast give a retail planner a better starting point than repeating the previous week? This project tests that question on 20 historical UK retail SKUs, then shows how to turn a forecast into a reviewable stock target.

**Method.** Clean and aggregate 541,909 invoice lines (457,947 eligible UK positive-purchase lines across all products and 19,071 in the priority cohort). Choose priority SKUs before any validation; use only information available before each forecast week. Select the model using three expanding-history validation folds. Keep the final eight weeks (160 SKU-week predictions, 89,718 observed units) separate.

| Candidate | Validation WAPE | Holdout WAPE | Holdout MAE, units/SKU-week | Holdout signed bias |
|---|---:|---:|---:|---:|
| Last-week repeat | 65.2% | 69.5% | 389.6 | +1.9% |
| Four-week repeat | 69.4% | 71.0% | 398.1 | −9.6% |
| Trailing four-week mean | 56.3% | 57.9% | 324.7 | −3.0% |
| Smaller histogram gradient boosting | 56.2% | 56.4% | 316.3 | −25.6% |
| Larger histogram gradient boosting (validation-selected) | 55.9% | 57.1% | 320.2 | −27.4% |

**What changed the recommendation.** The validation-selected model improved held-out WAPE by 12.4 percentage points versus last-week repeat, but only by 0.8 points versus the trailing mean and with much more underforecast bias. The smaller boosted model had the lowest retrospective holdout WAPE, but model selection stayed with the validation winner. Use the trailing mean as the first low-complexity, low-bias *pilot candidate*, and compare it with calibrated or asymmetric-loss models on a fresh evaluation window. An accuracy-first winner is not an automatic replenishment winner.

**Concrete planning example.** In the week of November 28, SKU 85123A's selected-model forecast was 561.6 units. Adding a 356-unit buffer derived from pre-holdout residuals gave an order-up-to illustration of 918 units; observed sales were 655. Across the holdout, observed sales were at or below the illustrative targets in 136 of 160 SKU-weeks (85%). That is not a stockout or achieved service-level estimate: historical on-hand units, lead times, lost sales, product margins and inventory costs are absent.

**Next experiment.** Obtain inventory-position and lead-time history; compare the simple baseline and a calibrated model in a fresh historical simulation with stockout and holding costs. Report asymmetric cost and service-level trade-offs by SKU volume, not just average error.

[Method and instructions](README.md) · [Full metrics](results/metrics.json) · [UCI source](https://doi.org/10.24432/C5BW33)

## What if shortages cost more?

The [scenario report](results/stocking_tradeoffs.csv) charges one point per overforecast unit and either one, two, or four points per underforecast unit. It chooses the model for each scenario on the earlier validation weeks, then scores that choice on the last eight weeks. It compares the raw weekly forecasts, not the buffered inventory targets.

With equal penalties, validation picks gradient boosting. With shortages costing twice as much, it picks the four-week average. On the holdout, that average scored 79,286 penalty points versus 89,123 for the original boosting model, about 11% lower. It also wins under the 4:1 assumption. These are assumed penalties, not currency, actual shortages, or proof of savings.

## Reproduction notes

The source is Daqing Chen's [Online Retail dataset](https://doi.org/10.24432/C5BW33), published by the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No original invoice records or customer identifiers are bundled.

The analysis uses complete Monday–Sunday weeks of UK sales. It excludes cancellations, nonpositive prices and quantities, and codes outside the merchandise-code filter. Priority products are chosen using sales strictly before June 6, 2011. Empty product-weeks indicate zero **recorded sales**, not necessarily zero demand. Features use prior weeks only. The last eight weeks are separate one-week-ahead forecasts, not a single eight-week forecast.

If the automatic download doesn't work, download the [official archive](https://archive.ics.uci.edu/dataset/352/online+retail) and run `python forecast.py --source "C:/path/to/online-retail.zip"` from the same Python environment. The extracted workbook is also supported.
