"""9차: 줄마다 가격의 실제 정의(조사 도시, 등급, 단위)를 원자료에서 다시 확인하고, 조사 도시를 전 기간으로 고른 것이 점수에 영향을 주는지 본다.

    python scripts/research/r9/definition9.py --kamis kamis_raw.parquet --r8 out/r8 --work out/r9    # definition9.csv, city_choice9.csv

8차는 신규 품목의 조사 도시를 '전 기간 조사일의 80% 이상인 도시'로 골랐다. 앞날의 조사 여부가 들어간 규칙이다. 여기서는 해마다 그 전해까지의 조사만 보고 고른 줄과 견준다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "r8"))
import series8 as X

CITY = {"1101": "서울", "2100": "부산", "2200": "대구", "2401": "광주", "2501": "대전"}


def causal(city: pd.DataFrame) -> pd.Series:
    """해마다 앞선 두 해(첫 두 해는 그때까지)의 조사만으로 도시를 고른 줄. 도시가 바뀌면 그 해부터 값의 정의도 바뀐다."""
    city = city.dropna(how="all")
    out = []
    for y, g in city.groupby(city.index.year):
        past = city[(city.index.year < y) & (city.index.year >= y - 2)]
        if len(past) < 60:
            past = city[city.index.year <= y].iloc[:60]
        core = past.columns[past.notna().mean() >= 0.8]
        if len(core) < 2:
            continue
        filled = city[core].ffill(limit=5).loc[g.index]
        need = max(2, len(core) - 1)
        ok = (g[core].notna().sum(axis=1) >= min(3, need)) & (filled.notna().sum(axis=1) >= need)
        out.append(np.log(filled[ok].mean(axis=1)))
    return pd.concat(out) if out else pd.Series(dtype=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamis", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_parquet(a.kamis)
    if "p" not in d:
        d["p"] = pd.to_numeric(d.exmn_dd_avg_prc, errors="coerce") / pd.to_numeric(d.unit_sz, errors="coerce")
        d["date"] = pd.to_datetime(d.exmn_ymd)
    d["sgg_cd"] = d.sgg_cd.astype(str)
    d = d[d.sgg_cd.isin(X.CITIES) & (d.p > 0)]
    s = pd.read_parquet(a.r8 / "series8.parquet")
    rows, cmp = [], []
    for key, (item, ko, names, cat, kind) in X.S.items():
        grade = "상품" if key == "citrus_old" else X.TOP.get(item, "상품")
        city = X.city_table(d, item, names, grade).dropna(how="all")
        if city.empty:
            continue
        strict = kind == "old" and not key.startswith("bulb")
        used = list(city.columns) if strict else list(city.columns[city.notna().mean() >= 0.8])
        recent = city[city.index >= city.index[-1] - pd.Timedelta(days=365)]
        now = [c for c in used if recent[c].notna().mean() >= 0.5]
        q = d[(d.item_nm == item) & d.vrty_nm.isin(names) & (d.grd_nm == grade)]
        rows.append({"key": key, "ko": ko, "variety": "·".join(names), "grade": grade, "unit": "·".join(q[q.date >= recent.index[0]].unit.astype(str).unique()[:3]) if "unit" in q else "", "price_type": "중도매인 판매가격(도매가)",
                     "cities_used": len(used), "cities_recent": len(now), "city_names": "·".join(CITY[c] for c in used), "city_names_recent": "·".join(CITY[c] for c in now), "average": "도시별 값의 단순 평균(빠진 도시는 앞 조사 값을 다섯 번까지)",
                     "first": city.index[0].date(), "last": city.index[-1].date()})
        if strict:
            continue
        old = s[s.key == key].set_index("date").x
        new = causal(city)
        j = pd.concat([old, new], axis=1, keys=["old", "new"])
        both = j[j.index >= "2022-01-01"].dropna()
        if len(both) < 100:
            continue
        gap = both.old - both.new
        ch = lambda c, h, both=both: both[c].shift(-h) - both[c]
        cmp.append({"key": key, "ko": ko, "days_old": int(j[j.index >= "2022-01-01"].old.notna().sum()), "days_causal": int(j[j.index >= "2022-01-01"].new.notna().sum()), "same_value_pct": (gap.abs() < 1e-6).mean() * 100,
                    "level_gap_pct": np.expm1(gap.abs()).mean() * 100, "corr_change7": ch("old", 5).corr(ch("new", 5)), "abs_change7_old": np.expm1(ch("old", 5).abs()).mean() * 100, "abs_change7_causal": np.expm1(ch("new", 5).abs()).mean() * 100})
    t, c = pd.DataFrame(rows), pd.DataFrame(cmp)
    t.to_csv(a.work / "definition9.csv", index=False)
    c.round(3).to_csv(a.work / "city_choice9.csv", index=False)
    print(t[["key", "grade", "unit", "cities_used", "cities_recent", "city_names", "city_names_recent"]].to_string())
    print(c.round(2).to_string())
