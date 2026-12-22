import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_algorithm.py"
spec = importlib.util.spec_from_file_location("validate_algorithm", SCRIPT)
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)


def test_factor_score_rewards_a_real_factor_and_not_noise():
    rng = np.random.default_rng(1)
    years = np.repeat(np.arange(2010, 2027), 12)
    x = np.repeat(rng.normal(size=17), 12)
    df = pd.DataFrame({"year": years, "real": x, "noise": np.repeat(rng.normal(size=17), 12),
                       "design": 7.0, "actual": 7.0 + 0.2 * x})
    before = lambda d, t: d[d.year < t.year.iloc[0]]  # noqa: E731
    assert va.score_factor(df, "real", "design", "year", 24, before)["past_change"] < -3
    assert va.score_factor(df, "noise", "design", "year", 24, before)["past_change"] > -1
