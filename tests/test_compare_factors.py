import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare_factors as cf  # noqa: E402


def make(effect: float, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    cuts = pd.period_range("2010-01", "2026-10", freq="M")
    x = pd.Series(rng.normal(size=len(cuts)), cuts)
    rows = [(c, c + h, h) for c in cuts for h in range(1, 13) if c + h <= cuts[-1]]
    df = pd.DataFrame(rows, columns=["cut", "month", "h"])
    df["design"] = 7.0
    df["actual"] = 7.0 + effect * df.cut.map(x) + rng.normal(size=len(df)) * 0.02
    df["year"] = df.month.dt.year
    return df, x


def test_single_uses_only_months_known_at_the_forecast():
    df, x = make(0.1)
    s = cf.Single(df)
    before = s.predict(x.to_numpy()[: len(s.cuts)])
    late = df.month > pd.Period("2020-06", "M")
    changed = cf.Single(df.assign(actual=df.actual.where(~late, 9.0)))
    after = changed.predict(x.to_numpy()[: len(s.cuts)])
    early = s.d.cut <= pd.Period("2020-06", "M")
    assert np.allclose(before[early], after[early])
    assert not np.allclose(before[~early], after[~early])


def test_single_finds_a_real_factor():
    df, x = make(0.1)
    s = cf.Single(df)
    g = cf.gains(s, s.predict(x.to_numpy()[: len(s.cuts)]))
    assert g.loc[2017:2026].mean() < -4


def test_new_factor_is_hidden_until_it_is_published(tmp_path):
    (tmp_path / "factors").mkdir()
    months = pd.period_range("2015-01", "2018-12", freq="M")
    value = [100.0 * (1.1 if m.year == 2018 else 1.0) for m in months]
    known = [(m + 2).to_timestamp().strftime("%Y-%m-%d") for m in months]  # 두 달 뒤 1일 발표
    pd.DataFrame({"item": "all", "factor": "사료값", "month": months.astype(str), "value": value,
                  "known": known}).to_csv(tmp_path / "factors" / "cost.csv", index=False)

    class Fake:
        dir = tmp_path

    cuts = [pd.Period("2018-01", "M"), pd.Period("2018-02", "M")]
    table, category, _ = cf.from_files(Fake(), "beef", cuts)
    # 2월 5일에는 2017년 12월 값까지, 3월 5일에는 2018년 1월 값까지 안다.
    assert table["사료값"].tolist() == pytest.approx([0.0, np.log(1.1)])
    assert category["사료값"] == "생산 비용"


def test_months_without_an_event_count_as_zero(tmp_path):
    (tmp_path / "factors").mkdir()
    pd.DataFrame({"item": "beef;pork", "factor": "구제역", "month": ["2017-02", "2019-01"], "value": [8, 3],
                  "known": ["2017-02-13", "2019-01-31"], "note": "발생 목록. 기록 시작 2010-01"}).to_csv(
        tmp_path / "factors" / "disease.csv", index=False)

    class Fake:
        dir = tmp_path

    cuts = [pd.Period(m, "M") for m in ("2016-06", "2017-03", "2017-09", "2019-01")]
    table, _, rare = cf.from_files(Fake(), "pork", cuts)
    assert table["구제역"].tolist() == pytest.approx([0, np.log1p(8), 0, np.log1p(3)])
    assert rare == {"구제역"}
    assert cf.from_files(Fake(), "onion", cuts)[0].empty


def test_holiday_counts_only_what_differs_from_usual(tmp_path):
    (tmp_path / "factors").mkdir()
    rows = [("설날", f"{y}-02", 10 if y < 2020 else 1) for y in range(2005, 2021)]
    pd.DataFrame(rows, columns=["factor", "month", "value"]).assign(item="all", known="2004-01-01").to_csv(
        tmp_path / "factors" / "demand.csv", index=False)

    class Fake:
        dir = tmp_path

    s = cf.holidays(Fake())["설날 대목"]
    assert s[pd.Period("2015-02", "M")] == pytest.approx(0)
    assert s[pd.Period("2020-01", "M")] == pytest.approx((20 - 11) / 21)  # 2월 1일이면 대목 대부분이 1월
