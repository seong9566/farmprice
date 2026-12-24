"""6차 환율·국제시장과 협회 주간 시황의 시험: 미래 값 유출, 당김, 표 읽기."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/research/r6"))
import fetch_kmta_week as W  # noqa: E402
import intl6 as I  # noqa: E402


def made():
    rng = np.random.default_rng(0)
    months, days = pd.period_range("2005-01", "2022-12", freq="M"), pd.bdate_range("2005-01-01", "2022-12-31")
    walk = lambda index, size: pd.Series(rng.normal(0, size, len(index)).cumsum(), index)  # noqa: E731
    price = {i: walk(months, 0.04) + 8 for i in ("pork", "beef")}
    src = I.Sources(day_fx=walk(days, 0.004) + 7, eu=walk(pd.date_range("2005-01-02", "2022-12-25", freq="W"), 0.01), fx=walk(months, 0.01) + 7,
                    world={i: walk(months, 0.03) for i in price}, feed=walk(months, 0.03), cost={i: walk(months, 0.03) + 8 for i in price}, price=price)
    rows = [{"item": i, "cut": c, "goal": c + h, "h": h, "actual": price[i].get(c + h, np.nan), "oper": price[i][c], "last": price[i][c], "normal": 8.0}
            for i in price for c in months[60:] for h in range(1, 7)]
    return pd.DataFrame(rows), src


def test_fx_adj_does_not_see_the_future_but_sees_the_past():
    b, src = made()
    few = {"fx_adj": I.VARIANTS["fx_adj"], "all": I.VARIANTS["all"]}
    cut = pd.Period("2018-04", freq="M")
    pick = lambda d: d[d.cut == cut][list(few)].to_numpy(float)  # noqa: E731
    d = pick(I.predict(b, src, few)[0])
    assert np.isfinite(d).all()
    bad, spoiled = I.spoil(src, b, cut)
    assert np.array_equal(pick(I.predict(spoiled, bad, few)[0]), d)
    bad, spoiled = I.spoil(src, b, cut - 1)  # 검사가 헛돌지 않는지: 아는 값을 바꾸면 예측이 바뀐다
    assert not np.allclose(pick(I.predict(spoiled, bad, few)[0]), d)


def test_shrink_pulls_to_zero_with_48_months():
    x = np.random.default_rng(1).normal(0, 1, (480, 1))
    assert np.isclose(I.shrink(x, 2 * x[:, 0], 48)[0], 1.0) and np.isclose(I.shrink(x, 2 * x[:, 0], 480)[0], 2 / 1.1)


def test_won_cost_multiplies_the_rate_once():
    m = pd.period_range("2020-01", periods=4, freq="M")
    trade = pd.DataFrame({"month": m, "country": "US", "kg": 100.0, "usd": 300.0})
    assert np.allclose(np.exp(I.won_cost(trade, pd.Series(np.log(1200.0), m)).dropna()), 3600)


def test_weekly_sheet_is_read_by_column_and_across_new_year():
    head = "   구 분          12월30일   12월31일   1월1일   1월2일     한주평균     전주평균"
    at = [head.index(s) + len(s) for s in ("12월30일", "12월31일", "1월1일", "1월2일", "한주평균")]

    def line(name, values):
        s = list(name.ljust(90))
        for end, v in zip(at, values):
            s[end - len(v):end] = v
        return "".join(s)

    text = "\n".join([head, line("탕박 가격(원)", ["5,000", "5,100", "", "5,200", "5,100"]), line("  두수(두)", ["100", "200", "", "300", "200"]),
                      line("제주 가격(원)", ["4,900", "", "", "5,000", "4,950"]), line("제외 두수(두)", ["90", "", "", "80", "85"]),
                      line("한우 전국가격", ["20,000", "", "", "21,000", "20,500"]), line("거세 전국두수", ["10", "", "", "20", "15"])])
    d = pd.DataFrame(W.parse(text, "2024-01-08"))
    pork = d[d["item"] == "pork"].set_index("date")
    assert list(pork.index.astype(str)) == ["2023-12-30", "2024-01-02"] and list(pork.price) == [4900, 5000] and list(pork.heads) == [90, 80]
    assert set(d[d["item"] == "beef"].definition) == {"거세"} and len(d[d["item"] == "pork_all"]) == 3
