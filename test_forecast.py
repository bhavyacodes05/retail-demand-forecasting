import unittest

import numpy as np
import pandas as pd

from forecast import (COHORT_CUTOFF, END_WEEK, FOLDS, HOLDOUT_START, START_WEEK,
                      features, make_panel, replenish, scores, validation)


class ForecastTests(unittest.TestCase):
    def test_lags_do_not_see_current_labels_or_other_skus(self):
        panel = pd.DataFrame({
            "StockCode": ["10001"] * 10 + ["10002"] * 10,
            "week": list(pd.date_range(START_WEEK, periods=10, freq="W-MON")) * 2,
            "units": list(range(1, 11)) + list(range(101, 111)),
        })
        changed = panel.copy()
        changed.loc[8, "units"] = 9999
        self.assertEqual(features(panel).iloc[0]["lag_1"], 8)
        self.assertEqual(features(changed).iloc[0]["lag_1"], 8)
        self.assertEqual(features(changed).iloc[2]["lag_1"], 108)
        self.assertEqual(features(changed).iloc[0]["mean_8"], 4.5)
        self.assertEqual(features(changed).iloc[1]["lag_1"], 9999)

    def test_cohort_is_fixed_before_first_validation_and_regularized(self):
        original = [{"InvoiceNo": "101", "StockCode": "10001", "Quantity": 3,
                     "InvoiceDate": w, "Country": "United Kingdom", "UnitPrice": 2}
                    for w in pd.date_range(START_WEEK, periods=19, freq="W-MON")]
        later = [
            dict(original[0], StockCode="10002", Quantity=999911, InvoiceDate=COHORT_CUTOFF),
            dict(original[0], InvoiceNo="C11", Quantity=20),
            dict(original[0], StockCode="POST", Quantity=20),
            dict(original[0], Quantity=-2),
            dict(original[0], UnitPrice=0),
            dict(original[0], Country="France", Quantity=20),
        ]
        panel, counts = make_panel(pd.DataFrame(original + later), top_n=1)
        self.assertEqual(panel["StockCode"].unique().tolist(), ["10001"])
        self.assertEqual(panel["units"].sum(), 57)
        self.assertEqual(panel["week"].iloc[-1], END_WEEK)
        self.assertEqual(counts["cohort_invoice_lines"], 19)
        self.assertEqual(len(panel), 52)

    def test_selection_folds_and_holdout_do_not_overlap(self):
        panel = pd.DataFrame({"StockCode": "10001",
                              "week": pd.date_range(START_WEEK, END_WEEK, freq="W-MON"),
                              "units": np.arange(52)})
        val = validation(features(panel), "last_week")
        self.assertEqual(len(val), 12)
        self.assertLess(val["week"].max(), HOLDOUT_START)
        self.assertEqual(val["fold_start"].nunique(), len(FOLDS))
        np.testing.assert_array_equal(val["units"] - val["predicted_units"], np.ones(12))

    def test_wape_denominator_and_bias_direction(self):
        self.assertEqual(scores([100, 0], [90, 20])["wape_pct"], 30.0)
        self.assertEqual(scores([100, 0], [90, 20])["mae_units"], 15.0)
        self.assertEqual(scores([100, 0], [90, 20])["signed_bias_pct"], 10.0)
        self.assertIsNone(scores([0], [10])["wape_pct"])

    def test_inventory_buffer_is_based_on_validation_not_holdout_actuals(self):
        oof = pd.DataFrame({"StockCode": ["a", "a", "b"], "units": [9, 15, 2],
                            "predicted_units": [10, 10, 6]})
        hold = pd.DataFrame({"week": ["future", "future"], "StockCode": ["a", "b"],
                             "predicted_units": [4.8, 10], "units": [200, 0]})
        np.testing.assert_array_equal(replenish(oof, hold)["order_up_to_units"], [10, 10])
        self.assertEqual(replenish(oof, hold)["buffer_units"].iloc[1], 0)


if __name__ == "__main__":
    unittest.main()
