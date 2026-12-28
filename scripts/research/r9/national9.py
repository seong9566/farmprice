"""9차 전국 공급 예측(탐색): 도축 마릿수, 돼지고기·쇠고기·양파·마늘 수입량, 축산 재고, 작물 생산량.

    python scripts/research/r9/national9.py --work out/r9 --data-dir data --kosis data/raw/kosis_r9    # national_scores.csv, national_pred.csv

월별: 기준은 지난달 말. h달 뒤 값을 '작년 같은 달', '최근 석 달 전년비를 곱한 값', '릿지(전년비, 평일 수, 사육 마릿수 전년비)'로 맞힌다.
공표 지연: 도축·수입 1달, 재고 2달, 사육 마릿수는 조사 기준월(3·6·9·12월 1일) 2달 뒤부터. KOSIS 값은 나중에 고친 최종값이다.
연간 생산량: 그해 재배면적이 공표된 뒤 '면적 × 최근 5년 평균 단수'로 맞히고 작년 생산량, 작년 단수와 견준다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERD = {
    "pork": ("DT_1EO312", [("", "2개월미만"), ("", "2~4개월"), ("", "4~6개월")]),
    "hanwoo": ("DT_1EO222", [("수컷", "1~2세"), ("수컷", "2세이상"), ("암컷", "2세이상")]),
}


def jsonl(folder: Path):
    for f in sorted(folder.glob("*.jsonl")):
        with open(f) as fh:
            yield from (json.loads(line) for line in fh)


def series(data: Path) -> dict[str, tuple[pd.Series, int]]:
    out = {}
    s = pd.read_csv(data / "raw/kmta/slaughter.csv")
    for k in ("pork", "hanwoo"):
        out[f"도축_{k}"] = (pd.Series(s[k].to_numpy(), index=pd.PeriodIndex(s.month, freq="M")), 1)
    for item in ("pork", "beef", "onion", "garlic"):
        r = pd.DataFrame(jsonl(data / f"raw/customs_trade/{item}")).drop_duplicates()
        r = r[r.year.str.fullmatch(r"\d{4}\.\d{2}")]
        if item == "onion":
            r = r[r.hsCd.str.startswith("070310")]
        m = r.assign(ton=pd.to_numeric(r.impWgt) / 1000).groupby("year").ton.sum()
        m.index = pd.PeriodIndex(m.index.str.replace(".", "-", regex=False), freq="M")
        out[f"수입_{item}"] = (m, 1)
    p = pd.read_csv(data / "raw/kmta/pork_stock.csv")
    for origin in ("국내산", "수입산"):
        q = p[(p.origin == origin) & (p.part == "합계")]
        out[f"재고_돼지_{origin}"] = (pd.Series(q.ton.to_numpy(), index=pd.PeriodIndex(q.month, freq="M")), 2)
    return out


def workdays(p: pd.PeriodIndex) -> np.ndarray:
    return np.busday_count(p.start_time.values.astype("datetime64[D]"), (p + 1).start_time.values.astype("datetime64[D]"))


def herd_yoy(kosis: Path, kind: str) -> pd.DataFrame:
    table, cells = HERD[kind]
    h = pd.read_csv(kosis / "kosis_livestock_herd.csv", dtype=str)
    h = h[h.tbl_id == table].fillna("")
    out = {}
    for sex, age in cells:
        q = h[(h.c2 == sex) & (h["item"] == age)] if sex else h[h["item"] == age]
        q = q.drop_duplicates("period")
        v = pd.Series(pd.to_numeric(q.value).to_numpy(), index=pd.PeriodIndex([f"{x[:4]}-{int(x[4:]) * 3:02d}" for x in q.period], freq="M")).sort_index()
        out[sex + age] = np.log(v / v.reindex(v.index - 12).to_numpy())
    d = pd.DataFrame(out)
    d.index = d.index + 2
    return d.reindex(pd.period_range(d.index[0], d.index[-1] + 6, freq="M")).ffill(limit=5)


def monthly(name: str, s: pd.Series, lag: int, h: int, kosis: Path) -> pd.DataFrame:
    """기준월 말 o에서 o+h월을 맞힌다. 그때 알 수 있는 마지막 값은 o+1-lag월."""
    s = s[s > 0].sort_index()
    idx = pd.period_range(s.index[0], s.index[-1], freq="M")
    v = np.log(s.reindex(idx))
    yoy = v - v.shift(12)
    origins = idx[26:]
    herd = herd_yoy(kosis, name.split("_")[1]) if name.startswith("도축") else None
    rows = []
    for o in origins:
        goal, last = o + h, o + 1 - lag
        recent = [yoy.get(last - i, np.nan) for i in range(3)]
        base = v.get(goal - 12, np.nan)
        f = {"origin": o, "goal": goal, "base": base, "y": v.get(goal, np.nan), "last": v.get(last, np.nan), "r3": np.nanmean(recent) if np.isfinite(recent).any() else np.nan, "r1": recent[0],
             "wd": float(np.log(workdays(pd.PeriodIndex([goal]))[0] / workdays(pd.PeriodIndex([goal - 12]))[0]))}
        if herd is not None:
            f |= {f"herd{i}": herd[c].get(o, np.nan) for i, c in enumerate(herd)}
        rows.append(f)
    d = pd.DataFrame(rows)
    x = [c for c in d if c in ("r3", "r1", "wd") or c.startswith("herd")]
    d["ridge"] = np.nan
    for yr in sorted(d.goal.dt.year.unique()):
        tr = d[(d.goal <= pd.Period(f"{yr}-01") - lag - 1)].dropna(subset=["y", "base", "r3", "r1"])
        te = d.goal.dt.year == yr
        if len(tr) < 36:
            continue
        mu, sd = tr[x].mean(), tr[x].std().replace(0, 1)
        A = ((tr[x] - mu) / sd).fillna(0).to_numpy()
        b = np.linalg.solve(A.T @ A + 5 * np.eye(len(x)), A.T @ (tr.y - tr.base - (tr.y - tr.base).mean()).to_numpy())
        d.loc[te, "ridge"] = d.base[te] + (tr.y - tr.base).mean() + ((d.loc[te, x] - mu) / sd).fillna(0).to_numpy() @ b
    d["same_ly"] = d.base
    d["ly_x_recent"] = d.base + d.r3
    for c in ("same_ly", "ly_x_recent", "ridge", "last", "y"):
        d[c] = np.exp(d[c])
    return d.assign(series=name, h=h)[["series", "h", "origin", "goal", "y", "last", "same_ly", "ly_x_recent", "ridge"]]


def production(kosis: Path) -> pd.DataFrame:
    c = pd.read_csv(kosis / "kosis_crop_area_production.csv", dtype=str)
    c["crop"], c["what"] = c["item"].str.split(":").str[0], c["item"].str.split(":").str[1]
    c["value"], c["year"] = pd.to_numeric(c.value, errors="coerce"), c.period.str[:4].astype(int)
    rows = []
    for crop, g in c[~c.crop.isin(["합계", "과채류", "엽채류", "근채류", "조미채소", "기타"])].groupby("crop"):
        t = g.pivot_table(index="year", columns="what", values="value", aggfunc="first")
        if not {"면적", "생산량"} <= set(t):
            continue
        y = t["생산량"] / t["면적"]
        for yr in range(2017, 2027):
            if yr in t.index and yr - 1 in t.index and pd.notna(t["생산량"].get(yr)) and y.reindex(range(yr - 5, yr)).notna().sum() >= 4:
                rows.append({"series": f"생산_{crop}", "h": 0, "goal": yr, "y": t["생산량"][yr], "same_ly": t["생산량"][yr - 1], "area_x_yield5": t["면적"][yr] * y.reindex(range(yr - 5, yr)).mean(),
                             "area_x_yield1": t["면적"][yr] * y[yr - 1], "area_yoy": t["면적"][yr] / t["면적"][yr - 1] * 100 - 100, "yield_dev": y[yr] / y.reindex(range(yr - 5, yr)).mean() * 100 - 100})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--kosis", type=Path, required=True)
    a = ap.parse_args()
    pred = pd.concat([monthly(n, s, lag, h, a.kosis) for n, (s, lag) in series(a.data_dir).items() for h in (1, 3, 6)])
    prod = production(a.kosis)
    methods = ["last", "same_ly", "ly_x_recent", "ridge"]
    q = pred[pred.goal.dt.year.between(2020, 2026)].dropna(subset=["y", *methods])
    e = q[methods].sub(q.y, axis=0).abs().div(q.y, axis=0) * 100
    s = e.assign(series=q.series, h=q.h).groupby(["series", "h"]).mean().assign(n=q.groupby(["series", "h"]).size()).reset_index()
    m2 = ["same_ly", "area_x_yield5", "area_x_yield1"]
    e2 = prod[m2].sub(prod.y, axis=0).abs().div(prod.y, axis=0) * 100
    s2 = e2.assign(series=prod.series, h=0).groupby(["series", "h"]).mean().assign(n=prod.groupby(["series", "h"]).size()).reset_index()
    out = pd.concat([s, s2])
    out.round(3).to_csv(a.work / "national_scores.csv", index=False)
    pd.concat([q.astype({"goal": str, "origin": str}), prod]).round(3).to_csv(a.work / "national_pred.csv", index=False)
    print(out.round(1).to_string())
    print(e2.mean().round(2).to_dict())
