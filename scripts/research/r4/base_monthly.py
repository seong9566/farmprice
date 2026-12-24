"""일곱 가격의 운영 월 예측을 과거 모든 달에서 다시 만든다(표본 밖). R4의 월 모델이 이겨야 할 기준이자 오차 학습의 재료다.

    python scripts/research/r4/base_monthly.py --data-dir data --out data/processed/research-r4   # 약 1분(chronos는 fm.py 결과를 쓴다)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from farmprice.model import forecast as fc
from farmprice.model import fruit as fr
from farmprice.model import livestock as ls
from farmprice.model.panel import build_panel

SERIES = ("onion", "bulb", "clove", "apple", "pear", "beef", "pork")
FIRST = pd.Period("2012-11", freq="M")


def prices(data_dir: Path) -> dict[str, pd.Series]:
    """화면에 나오는 월 도매가(로그). 통마늘은 조사가 없던 달을 앞 값으로 이은 것이다."""
    panel, live = build_panel(data_dir, weather=False), ls.build_panel(data_dir)
    return {"onion": fc.CropModel(panel, "onion", "wholesale").prices, "bulb": fc.CropModel(panel, "garlic", fc.BULB).prices,
            "clove": fc.CropModel(panel, "garlic", "wholesale").prices,
            **{i: np.log(fr.load_prices(data_dir, i)) for i in fr.ITEMS}, **{i: ls.log_prices(live, i, "wholesale") for i in ls.ITEMS}}


def carried(data_dir: Path) -> set:
    p = build_panel(data_dir, weather=False)
    return set(p[(p["item"] == "garlic") & p.bulb_carried.eq(True)].month)


def crops(data_dir: Path, supply_override=None) -> pd.DataFrame:
    """양파·통마늘·깐마늘·사과·배. 운영처럼 그해 12월까지, 12월 초부터 그해 11월 초까지 매달."""
    panel, out = build_panel(data_dir, weather=False), []
    for name, item, market in (("onion", "onion", "wholesale"), ("bulb", "garlic", fc.BULB), ("clove", "garlic", "wholesale")):
        m = fc.CropModel(panel, item, market)
        for cut in m.prices.index[m.prices.index >= FIRST]:
            year = (cut + 2).year if cut.month == 11 else (cut + 1).year
            try:
                p = m.predict(year, cut)
            except (ValueError, KeyError):
                continue
            value = fc.keep_near(p, p.log_price, p.log_current.iloc[0])
            out.append(pd.DataFrame({"series": name, "cut": cut, "month": p.month, "h": p.h, "oper": value, "last": p.log_current,
                                     "normal": p.log_normal, "supply_only": p.supply_only}))
    for item in fr.ITEMS:
        f = fr.Fruit(fr.load_prices(data_dir, item), fr.load_supply(data_dir, item), item)
        f.settled = True
        for cut in f.prices.index[f.prices.index >= FIRST]:
            year = (cut + 2).year if cut.month == 11 else (cut + 1).year
            try:
                p = f.predict(year, cut, (fr.METHOD[item], "current", "five_year_mean", "supply_calc"))
            except (ValueError, KeyError):
                continue
            out.append(pd.DataFrame({"series": item, "cut": cut, "month": p.month, "h": p.h, "oper": p[fr.METHOD[item]], "last": p.current,
                                     "normal": p.five_year_mean, "supply_only": p.supply_calc}))
    return pd.concat(out, ignore_index=True)


def livestock(series: dict[str, pd.Series], chronos: pd.DataFrame) -> pd.DataFrame:
    out = []
    for item in ls.ITEMS:
        s = series[item]
        ai = chronos[chronos.series == item].set_index("cut")
        for cut in s.index[(s.index >= FIRST - 24) & (np.arange(len(s)) >= ls.MIN_MONTHS)]:
            p = ls.predict(s, item, cut, cut + ls.HORIZON)
            value = p.log_price.to_numpy()
            if item == "pork":
                value = (value + ai.loc[str(cut), [f"h{h}" for h in p.h]].to_numpy(float)) / 2
            known = s[s.index <= cut]
            normal = [fc._normal_price(known[known.index < m], m) for m in p.month]
            out.append(pd.DataFrame({"series": item, "cut": cut, "month": p.month, "h": p.h, "oper": value, "last": p.log_current, "normal": normal,
                                     "supply_only": p.log_price}))
    return pd.concat(out, ignore_index=True)


def table(data_dir: Path, chronos: pd.DataFrame) -> pd.DataFrame:
    s = prices(data_dir)
    d = pd.concat([crops(data_dir), livestock(s, chronos)], ignore_index=True)
    skip = carried(data_dir)
    d["actual"] = [np.nan if n == "bulb" and m in skip else s[n].get(m, np.nan) for n, m in zip(d.series, d.month)]
    d["last_year"] = [s[n].get(m - 12, np.nan) if m - 12 <= c else np.nan for n, m, c in zip(d.series, d.month, d.cut)]
    d["last_year"] = d.last_year.fillna(d["last"])
    at = {n: pd.Series({c: fc._normal_price(v[v.index < c], c) for c in v.index}) for n, v in s.items()}
    d["normal_now"] = [at[n].get(c, np.nan) for n, c in zip(d.series, d.cut)]
    d["december"] = d.cut.dt.month == 11
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--series-only", action="store_true", help="fm.py에 줄 월 가격만 만든다")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.series_only:
        pd.concat([pd.DataFrame({"series": n, "month": v.index.astype(str), "log_price": v.to_numpy()}) for n, v in prices(args.data_dir).items()]
                  ).to_parquet(args.out / "monthly_series.parquet", index=False)
        return
    d = table(args.data_dir, pd.read_parquet(args.out / "fm_chronos2.parquet"))
    d.assign(cut=d.cut.astype(str), month=d.month.astype(str)).to_parquet(args.out / "base_monthly.parquet", index=False)
    q = d[d.december & (d.month.dt.year == d.cut.dt.year + 1) & (d.month.dt.year >= 2017) & d.actual.notna()]
    print((np.exp(q.oper - q.actual) - 1).abs().mul(100).groupby(q.series, sort=False).agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
