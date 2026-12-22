import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare_methods as cm  # noqa: E402


class Spy:
    """학습에 들어온 달을 기록하는 가짜 모델."""

    seen: list = []

    def fit(self, x, y):
        Spy.seen.append(x[:, 0].max())
        return self

    def predict(self, x):
        assert (Spy.seen[-1] <= x[:, 1]).all()  # 학습한 달은 모두 예측 시점 이전이다
        return np.zeros(len(x))


def test_walk_trains_only_on_months_already_known():
    rows = [(cut, cut + h) for cut in pd.period_range("2014-01", "2017-12", freq="M") for h in range(1, 13)]
    df = pd.DataFrame(rows, columns=["cut", "month"]).assign(actual=7.0, base=7.0)
    df["m"], df["c"] = df.month.map(lambda p: p.ordinal), df.cut.map(lambda p: p.ordinal)
    out = cm.walk(df, ["m", "c"], Spy, "base")
    assert Spy.seen and out[df.cut >= cm.FIRST_CUT].notna().all()


def test_challenger_needs_the_confirmation_period():
    years = range(2017, 2027)
    by_year = pd.concat([pd.DataFrame({
        "item": item, "market": "retail", "method": m, "year": years,
        "error": [a if y <= 2021 else b for y in years]})
        for item in ("beef", "pork") for m, a, b in (("design", 5.0, 5.0), ("new", 3.0, 6.0 if item == "beef" else 4.0))])
    by_year = pd.concat([by_year, *[by_year[by_year["item"] == "beef"].assign(item=i, market=k)
                                    for i in ("onion", "garlic") for k in ("wholesale", "retail")]])
    period = np.where(by_year.year <= 2021, "select", "confirm")
    total = by_year.groupby(["item", "market", "method", period]).error.mean().unstack().reset_index()
    chosen = cm.choose(total, by_year).set_index("item")
    assert (chosen.challenger == "new").all()
    assert not chosen.adopt["beef"] and chosen.adopt["pork"]


def test_linear_model_stays_finite_when_a_quiet_input_jumps():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=200), rng.normal(size=200) * 1e-9])
    model = cm.learners()["ridge"]().fit(x, x[:, 0] * 0.1)
    assert abs(model.predict(np.array([[0.0, 1.0]]))[0]) < 1
