"""The post hoc late filing checks count each report once per side and bucket by lag."""

import numpy as np
import pandas as pd

from src.event_study import late_post_hoc


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame({
        "doc_id": np.repeat(np.arange(100), 4),
        "filer_name": np.repeat([f"m{i % 10}" for i in range(100)], 4),
        "lag_days": rng.integers(1, 200, n),
        "sign": rng.choice([-1.0, 1.0], n),
        "car_pre": rng.normal(0, 0.02, n),
        "signed_w": rng.normal(0, 0.02, n),
    })
    d["late"] = (d["lag_days"] > 45).astype(float)
    return d


def test_each_report_counts_once_per_side():
    d = frame()
    out = late_post_hoc(d)["per_report"]
    sides = d.groupby(["doc_id", "late"]).size()
    assert out["reports"] == 100
    assert out["late_groups"] == int((sides.index.get_level_values("late") == 1).sum())
    assert out["late_groups"] + out["on_time_groups"] == len(sides)


def test_lag_buckets_cover_every_trade():
    d = frame()
    assert sum(b["n"] for b in late_post_hoc(d)["by_lag"]) == len(d)


def test_planted_late_effect_survives_the_reversal_control():
    d = frame()
    d.loc[d["late"] == 1, "signed_w"] -= 0.02
    rc = late_post_hoc(d)["reversal_control"]
    assert rc["late_diff"] < -0.01 and rc["late_t"] < -3
