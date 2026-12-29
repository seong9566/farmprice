"""9차 부위별: 돼지 다섯 부위 도매가(월, 다봄 지수)와 돼지·소고기 부위별 소매가(aT, 일별)의 다음 달 값을 말일과 23일 기준으로 맞힌다.

    python scripts/research/r9/cuts9.py --data-dir data --work out/r9 --experts experts9.parquet    # cuts9_pred.csv, cuts9_scores.csv

도매(월 자료)
  말일 기준: c달까지의 부위 가격을 안다. 23일 기준: c-1달까지만 알고, c달은 23일까지의 경락가로 짐작한다.
  ecm8    8차 식(경락가 변화 둘, 장기 관계에서 벗어난 정도, 경락가의 계절 변화)
  ecm9    ecm8에 9차 경락가 예측(다음 달 예상 변화)을 계절 변화 대신 넣은 것
  avg9    ecm8, ecm9, 계절 반영(sflat)의 단순 평균 (주 후보)
소매(일별 자료)
  now, ma7, 계절 반영, 그리고 경락가 변화와 벌어짐을 넣은 릿지(ret9)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent / "r8"))
sys.path.insert(0, str(Path(__file__).parent))
import cuts8 as C

FIRST = pd.Period("2017-01", freq="M")
HEAD = ("2022-01", "2026-11")


def carcass(work: Path, name: str, item: str) -> pd.DataFrame:
    """경락가의 기준일별 이번 달·다음 달 예측(로그 가격)과 이달 누계 평균."""
    e = pd.read_parquet(work / name, columns=["key", "date", "target", "now", "lgbs", "lgbn", "krid", "rid"])
    e = e[(e.key == item) & e.target.isin(["m0", "m1"])]
    e["p"] = e.now + e[["lgbs", "lgbn", "krid", "rid"]].mean(axis=1)
    return e.pivot(index="date", columns="target", values="p").join(e.drop_duplicates("date").set_index("date").now).sort_index()


def wholesale(p: pd.Series, a: pd.Series, day: pd.DataFrame, base_day: int) -> pd.DataFrame:
    """base_day=31이면 말일(c달 가격을 앎), 23이면 c-1달까지만 앎. 배우는 줄도 같은 규칙으로 만든다."""
    d = day.copy()
    d["m"] = d.index.to_period("M")
    pick = d[d.index.day <= base_day].groupby("m").tail(1).set_index("m")  # 그 달 기준일의 경락가 예측
    rows = []
    now_a = a.copy()  # c달 경락가: 말일이면 실제, 23일이면 m0 예측
    if base_day < 31:
        now_a = pick.m0.reindex(a.index).fillna(a)  # 예측이 없는 옛 달은 실제 값(배우는 줄에만 쓰임)
    known = 0 if base_day >= 31 else 1  # 아는 마지막 부위 가격은 c-known
    ap1 = pick.m1.reindex(a.index)
    for c in p.index:
        t = c + 1
        if t < FIRST or t > p.index[-1] or not np.isfinite(p.get(t, np.nan)) or not np.isfinite(p.get(c - known, np.nan)):
            continue
        past, au = p[:c - known], pd.concat([a[:c - 1], now_a[c:c]])
        last = past.iloc[-1]
        h = 1 + known
        prof, aprof = C.season_change(past, h), C.season_change(a[:c - 1], 1)
        row = {"origin": str(c), "target": str(t), "actual": p[t], "flat": last, "sflat": last + prof.get((c - known).month, 0.0)}
        both = pd.concat([past, a.reindex(past.index)], axis=1, keys=["p", "a"]).dropna()
        if len(both) >= 36:
            lev = np.polyfit(both.a, both.p, 1)
            idx = past.index
            nxt = a.shift(-known).reindex(idx) if known else a.reindex(idx)  # 기준 달의 경락가
            x = pd.DataFrame({"d0": nxt - a.shift(1 - known).reindex(idx), "d1": a.shift(1 - known).reindex(idx) - a.shift(2 - known).reindex(idx), "gap": past - np.polyval(lev, a.reindex(idx))}, index=idx)
            mon = pd.Series((idx + known).month, idx)
            x8 = x.assign(sa=mon.map(aprof))
            y = past.shift(-h) - past
            au1 = au.reindex([c]).iloc[0]
            q = {"d0": au1 - a.get(c - 1), "d1": a.get(c - 1) - a.get(c - 2), "gap": last - np.polyval(lev, a.get(c - known) if known else au1), "sa": aprof.get(c.month, np.nan)}
            row["ecm8"] = last + reg(x8, y, q)
            # 다음 달 경락가 예측(예상 변화). 옛 달은 그때의 계절 변화로 채운다
            exp = (ap1 - (now_a if known else a)).shift(-known).reindex(idx)
            x9 = x.assign(sa=exp.fillna(mon.map(aprof)))
            q9 = {**q, "sa": ap1.get(c, np.nan) - au1}
            if not np.isfinite(q9["sa"]):
                q9["sa"] = q["sa"]
            row["ecm9"] = last + reg(x9, y, q9)
            row["avg9"] = np.mean([row["ecm8"], row["ecm9"], row["sflat"]])
        rows.append(row)
    return pd.DataFrame(rows)


def reg(x: pd.DataFrame, y: pd.Series, q: dict) -> float:
    d = x.assign(y=y).dropna()
    if len(d) < 24 or not np.isfinite(list(q.values())).all():
        return np.nan
    b = C.ols(d.drop(columns="y").to_numpy(), d.y.to_numpy())
    return float(b[0] + np.dot(b[1:], [q[c] for c in d.columns if c != "y"]))


def retail(day: pd.Series, car: pd.DataFrame, base_day: int) -> pd.DataFrame:
    """일별 소매가의 다음 달 평균. 기준일은 그날 또는 앞 나흘 안의 마지막 조사일."""
    x = np.log(day)
    mon = np.log(day.groupby(day.index.to_period("M")).mean()[lambda s: day.groupby(day.index.to_period("M")).size() >= 10])
    month = x.index.to_period("M")
    pick = pd.Series(x.index, x.index)[x.index.day <= base_day].groupby(month[x.index.day <= base_day]).max()
    f = pd.DataFrame({"date": pick})
    f["now"] = x.reindex(f.date).to_numpy()
    f["ma7"] = np.log(day.rolling("7D").mean()).reindex(f.date).to_numpy()
    f["ma30"] = np.log(day.rolling("30D").mean()).reindex(f.date).to_numpy()
    c = car.reindex(f.date, method="ffill", tolerance=pd.Timedelta(days=6)) if len(car) else pd.DataFrame(index=f.date, columns=["now", "m1"], dtype=float)
    f["car"], f["car1"] = c.now.to_numpy(), c.m1.to_numpy()
    lag = car.now.rolling("30D").mean().reindex(f.date - pd.Timedelta(days=30), method="ffill", tolerance=pd.Timedelta(days=6)) if len(car) else pd.Series(np.nan, f.index)
    f["y"] = mon.reindex(f.index + 1).to_numpy()
    f["d_car"] = f.car - np.asarray(lag)
    f["d_exp"] = f.car1 - f.car
    f["rev"] = f.ma30 - f.now
    move = mon.reindex(f.index - 11).to_numpy() - mon.reindex(f.index - 12).to_numpy()
    f["season"] = f.ma7 + 0.5 * np.nan_to_num(move)
    f["move"] = np.nan_to_num(move)
    f["ret9"] = np.nan
    cols = [q for q in ("d_car", "d_exp", "rev", "move") if f[q].notna().sum() > 24]
    f["gap"] = np.nan
    for m in f.index:
        tr = f[(f.index + 1 < m)].dropna(subset=["y", *cols])
        q = f.loc[[m]]
        if len(tr) < 24 or q[cols].isna().any(axis=1).iloc[0]:
            continue
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        r = Ridge(alpha=10).fit((tr[cols] - mu) / sd, tr.y - tr.now)
        f.loc[m, "ret9"] = q.now.iloc[0] + r.predict((q[cols] - mu) / sd)[0]
    return f.dropna(subset=["y"]).reset_index(names="origin").assign(target=lambda q: (q.origin + 1).astype(str), actual=lambda q: q.y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--experts", default="experts9.parquet")
    ap.add_argument("--until", default="2026-11", help="이 달 뒤의 정답은 채점하지 않는다")
    a = ap.parse_args()
    auction = C.load_auction(a.data_dir)
    car = {i: carcass(a.work, a.experts, i) for i in ("pork", "beef")}
    out = []
    for part, p in C.load_pork_wholesale(a.data_dir).items():
        for bd in (31, 23):
            q = wholesale(p, auction["pork"], car["pork"], bd)
            out.append(q.assign(species="pork", origin_type="국내산", part=part, stage="도매(부분육)", base_day=bd))
    if (a.data_dir / "raw/retail_price").exists():
        for item, codes in (("pork", None), ("beef", None)):
            d = C.load_retail(a.data_dir, item)
            for (cd, part, grade), g in d.groupby(["item_cd", "part", "grade"]):
                s = g.set_index("day").price.sort_index()
                if len(s) < 700:
                    continue
                imp = any(w in f"{part}{grade}" for w in ("수입", "미국", "호주")) or cd not in ("4301", "4304")
                for bd in (31, 23):
                    out.append(retail(s, car[item], bd).assign(species=item, origin_type="수입산" if imp else "국내산", part=f"{part} {grade}", stage="소매가(aT)", base_day=bd, item_cd=cd))
    r = pd.concat(out, ignore_index=True)
    r = r[r.target <= a.until]
    r.to_csv(a.work / "cuts9_pred.csv", index=False)
    rows = []
    for keys, g in r.groupby(["species", "origin_type", "stage", "part", "base_day"]):
        for w, (lo, hi) in {"head": HEAD, "dev": ("2017-01", "2021-12")}.items():
            q = g[(g.target >= lo) & (g.target <= hi)]
            for m in ("flat", "now", "ma7", "season", "sflat", "ecm8", "ecm9", "avg9", "ret9"):
                if m in q and q[m].notna().sum() >= 12:
                    e = (np.exp(q[m] - q.actual) - 1).abs() * 100
                    rows.append({**dict(zip(("species", "origin_type", "stage", "part", "base_day"), keys)), "window": w, "method": m, "n": int(e.notna().sum()), "mape": e.mean()})
    s = pd.DataFrame(rows)
    s.round(3).to_csv(a.work / "cuts9_scores.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(s.pivot_table(index=["window", "species", "stage", "origin_type", "part", "base_day"], columns="method", values="mape").round(2).to_string())
