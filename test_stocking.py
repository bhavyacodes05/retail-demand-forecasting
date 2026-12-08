import unittest

import pandas as pd

from stocking import compare_policies, error_units


class StockingTests(unittest.TestCase):
    def test_counts_under_and_over_separately(self):
        self.assertEqual(error_units([12, 3, 5], [6, 8, 5]), (6, 5))

    def test_model_selection_uses_validation_and_depends_on_penalty(self):
        validation = {
            "low": pd.DataFrame({"units": [10, 10], "predicted_units": [6, 10]}),
            "high": pd.DataFrame({"units": [10, 10], "predicted_units": [10, 16]}),
        }
        holdout = pd.DataFrame({"units": [20], "low": [20], "high": [11]})
        report = compare_policies(validation, holdout)
        winners = report[report["selected_on_validation"]].set_index("shortage_to_excess")
        self.assertEqual(winners["model"].to_dict(), {"1:1": "low", "2:1": "high", "4:1": "high"})
        self.assertEqual(winners.loc["2:1", "validation_penalty"], 6)
        self.assertEqual(winners.loc["2:1", "holdout_penalty"], 18)
