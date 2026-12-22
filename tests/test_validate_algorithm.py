import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_model import panel  # noqa: F401  (가짜 자료 fixture)

SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_algorithm.py"
spec = importlib.util.spec_from_file_location("validate_algorithm", SCRIPT)
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)


@pytest.mark.parametrize("item", ["onion", "garlic"])
@pytest.mark.parametrize("cut", ["2023-11", "2024-05", "2024-07"])
def test_crop_prediction_ignores_the_future(panel, item, cut):  # noqa: F811
    cut = pd.Period(cut, freq="M")
    changed = panel.copy()
    changed.loc[changed.month > cut, ["wholesale", "retail"]] *= 50
    # 그해 생산량은 7월 말에 발표되므로 7월 가격까지 아는 예측부터만 쓸 수 있다
    hidden = changed.year >= (2025 if cut.month == 7 else 2024)
    changed.loc[hidden, "production_t"] *= 50
    a, b = (va.Crop(p, item, "wholesale").predict(2024, cut).drop(columns="actual")
            for p in (panel, changed))
    pd.testing.assert_frame_equal(a, b)


def test_factor_score_rewards_a_real_factor_and_not_noise():
    rng = np.random.default_rng(1)
    years = np.repeat(np.arange(2010, 2027), 12)
    x = np.repeat(rng.normal(size=17), 12)
    df = pd.DataFrame({"year": years, "real": x, "noise": np.repeat(rng.normal(size=17), 12),
                       "design": 7.0, "actual": 7.0 + 0.2 * x})
    before = lambda d, t: d[d.year < t.year.iloc[0]]  # noqa: E731
    assert va.score_factor(df, "real", "design", "year", 24, before)["past_change"] < -3
    assert va.score_factor(df, "noise", "design", "year", 24, before)["past_change"] > -1
