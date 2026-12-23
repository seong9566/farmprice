"""묶음 F: 받아 둔 일별 경락가로 돼지·한우의 단기 기준 오차와 두수의 도움을 잰다(탐색, 채택 불가).

    python scripts/research/r2/livestock_daily.py --data-dir data --out data/processed/research-r2

지금 있는 자료는 돼지 2015-01~2019-06, 소 2015-01~2022-12의 '전체' 구분이다. 운영하는 정의(돼지 탕박, 한우 거세)와 다르고
확인 기간(2022~2026년)이 없어 채택 판정을 하지 않는다. 앞의 60%로 배우고 나머지를 채점한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd
import short_term as S
from judge import ape

GRADES = {"pork": ("등외제외",), "beef": ("1++", "1+", "1")}  # 소는 등급마다의 가격을 평균해 등급 구성의 흔들림을 뺀다
MIN_HEADS = {"pork": 1000, "beef": 100}
TARGETS = ("d1", "d3", "d7", "d14", "d21", "d30", "d60", "d90", "avg7", "avg30", "next_month")


def read(folder: Path, item: str) -> pd.DataFrame:
    """date별 price(로그 원/kg)와 heads(경매두수)."""
    rows = [json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.open(encoding="utf-8")]
    d = pd.DataFrame(rows)
    d = d[d.gradeNm.isin(GRADES[item]) & d.CTotAmt.notna()]
    d = d.assign(date=pd.to_datetime(d.auctYmd), won=pd.to_numeric(d.CTotAmt), n=pd.to_numeric(d.CTotCnt)).drop_duplicates(["date", "gradeNm"])
    g = d[d.won > 0].groupby("date")
    out = pd.DataFrame({"price": np.log(d.won.where(d.won > 0)).groupby(d.date).mean(), "heads": g.n.sum(), "kinds": g.size()})
    return out[(out.heads >= MIN_HEADS[item]) & (out.kinds == len(GRADES[item]))]


def features(d: pd.DataFrame) -> pd.DataFrame:
    p, day = d.price, d.index
    x = pd.DataFrame({f"chg{k}": p.to_numpy() - D.at_or_before(p, day - pd.Timedelta(days=k)) for k in (1, 3, 7, 14, 30, 60, 90)}, index=day)
    x["vs_ma7"], x["vs_ma30"] = p - p.rolling("7D").mean(), p - p.rolling("30D").mean()
    x["season_sin"], x["season_cos"] = (f(2 * np.pi * day.dayofyear / 365.25) for f in (np.sin, np.cos))
    x["season_sin2"], x["season_cos2"] = (f(4 * np.pi * day.dayofyear / 365.25) for f in (np.sin, np.cos))
    n = np.log(d.heads)
    x["heads_week"] = n.rolling("7D").mean() - n.rolling("56D").mean()
    x["heads_month"] = n.rolling("28D").mean() - n.rolling("180D").mean()
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, preds = [], []
    for item in GRADES:
        d = read(args.data_dir / "raw/ekape_auction" / item, item)
        x = features(d)
        volume = [c for c in x if c.startswith("heads")]
        cut = d.index[int(len(d) * 0.6)]
        goals = D.targets(d.price)
        for target in TARGETS:
            y = (goals[target] - d.price).to_numpy()
            ok = np.isfinite(y)
            train, test = ok & (D.target_end(d.index, target) < cut), ok & (d.index >= cut)
            t = pd.DataFrame({"item": item, "target": target, "date": d.index[test], "now": d.price[test], "actual": goals[target][test]})
            t["last"] = t.now
            t["ma7"] = d.price.rolling("7D").mean()[test]
            for name, cols in (("ridge", [c for c in x if c not in volume]), ("ridge_heads", list(x))):
                t[name] = t.now + S.ridge_fit(x.loc[train, cols].to_numpy(), y[train])(x.loc[test, cols].to_numpy())
            preds.append(t)
            rows.append({"item": item, "target": target, "from": str(t.date.min().date()), "to": str(t.date.max().date()), "n": len(t),
                         **{m: ape(t[m], t.actual).mean() for m in ("last", "ma7", "ridge", "ridge_heads")}})
    pd.concat(preds).to_parquet(args.out / "livestock_daily.parquet", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(args.out / "livestock_daily.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    main()
