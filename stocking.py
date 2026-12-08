"""Compare forecast quantities under illustrative shortage/excess penalties."""
import numpy as np
import pandas as pd

SHORTAGE_WEIGHTS = (1, 2, 4)


def error_units(actual, forecast):
    """Return (units forecast too low, units forecast too high)."""
    delta = np.asarray(actual, dtype=float) - np.asarray(forecast, dtype=float)
    return float(np.maximum(delta, 0).sum()), float(np.maximum(-delta, 0).sum())


def compare_policies(validation_predictions, holdout_predictions):
    """Pick each scenario's model on validation, then report holdout results."""
    def totals(frame):
        return error_units(frame["units"], frame["predicted_units"])

    validation = {name: totals(frame) for name, frame in validation_predictions.items()}
    holdout = {
        name: error_units(holdout_predictions["units"], holdout_predictions[name])
        for name in validation
    }
    rows = []
    for weight in SHORTAGE_WEIGHTS:
        winner = min(validation, key=lambda name: (weight * validation[name][0] + validation[name][1], name))
        for name, (v_short, v_excess) in validation.items():
            h_short, h_excess = holdout[name]
            rows.append({
                "shortage_to_excess": f"{weight}:1",
                "model": name,
                "selected_on_validation": name == winner,
                "validation_penalty": weight * v_short + v_excess,
                "holdout_penalty": weight * h_short + h_excess,
                "holdout_short_units": h_short,
                "holdout_excess_units": h_excess,
            })
    return pd.DataFrame(rows)
