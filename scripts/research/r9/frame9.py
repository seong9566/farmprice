"""9차 특징 표: 8차 뼈대(frame8)에 경매 선행 특징, 농업관측 전망, 시계열 AI 경로를 붙인다. 특징은 기준일까지 공개된 것만 쓴다.

    python scripts/research/r9/frame9.py --r8 out/r8 --work out/r9      # frame9.parquet

월보는 등록 시각의 다음 날부터 쓴다. 월보 가격은 단위와 시장이 달라 '직전 달 실제 대비', '전년 같은 달 대비' 비율로만 우리 가격 수준에 옮긴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "r8"))
import frame8 as F

F.MONS = {**F.MONS, "m2": 2, "m12": 12}  # 8차 대상에 두 달 뒤와 열두 달 뒤를 더한다
F.TARGETS = (*F.DAYS, *F.AVGS, *F.MONS)

KREI = {  # 줄 → 월보 품목. 품종이 다른 줄은 가장 가까운 품목의 전망을 빌린다
    "baechu": "baechu", "baechu_spring": "baechu", "baechu_highland": "baechu", "baechu_fall": "baechu", "baechu_winter": "baechu", "radish": "radish", "radish_spring": "radish", "radish_highland": "radish",
    "radish_fall": "radish", "radish_winter": "radish", "yangbaechu": "yangbaechu", "carrot": "carrot", "daepa": "daepa", "jjokpa": "jjokpa", "onion": "onion", "clove": "clove", "tomato": "tomato", "cherry": "cherry",
    "cherry_daechu": "cherry", "strawberry": "strawberry", "watermelon": "watermelon", "chamoe": "chamoe", "pepper_green": "pepper_green", "pepper_cheongyang": "pepper_cheongyang", "pepper_oimat": "pepper_oimat",
    "paprika": "paprika", "aehobak": "aehobak", "cucumber_dadagi": "cucumber_dadagi", "cucumber_chwi": "cucumber_chwi", "cucumber_gasi": "cucumber_chwi", "apple": "apple", "apple_rep": "apple", "apple_hongro": "apple",
    "apple_tsugaru": "apple", "pear": "pear", "pear_rep": "pear", "citrus": "citrus", "citrus_noji": "citrus", "grape": "grape", "grape_shine": "grape", "grape_campbell": "grape", "grape_geobong": "grape", "peach": "peach",
    "persimmon": "persimmon", "potato": "potato", "pork": "pork",
}
STALE = 100  # 1·2월호가 없는 해가 있어 12월호가 석 달 간다
KCOLS = ["kr_age", "kr_dprev", "kr_dly", "kr_ship0", "kr_ship1", "kr_imp0"]
TCOLS = ["kr_ship_t", "kr_imp_t"]  # 목표 달에 따라 달라지는 것


def month_to_date(x: pd.Series) -> pd.Series:
    """기준일마다 이달 1일부터 그날까지의 평균(로그). 끝나지 않은 달을 월평균 자리에 쓸 때는 이것만 쓴다."""
    g = np.exp(x).groupby(x.index.to_period("M"))
    return np.log(g.cumsum() / (g.cumcount() + 1))


def year_ahead(f: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """열두 달 뒤의 계절 재료(U, N, L)를 다시 만든다. '목표 달의 1년 전'이 끝나지 않은 이번 달이므로 그날까지의 평균을 쓴다(독립 감사에서 찾은 누수를 고친 것)."""
    f = f.copy()
    for key, g in f.groupby("key", sort=False):
        x = series[series.key == key].set_index("date").x
        day = pd.DatetimeIndex(g.date)
        n = np.exp(x).groupby(x.index.to_period("M"))
        monthly, ma7 = np.log(n.mean())[n.size() >= F.MIN_MONTH_DAYS], np.log(np.exp(x).rolling("7D").mean())
        mtd, month = month_to_date(x).reindex(day).to_numpy(), day.to_period("M")
        mon = lambda j, mtd=mtd, monthly=monthly, month=month: mtd if j == 1 else monthly.reindex(month - 12 * (j - 1)).to_numpy()
        y1 = lambda j, ma7=ma7, day=day: F.before(ma7, day - pd.Timedelta(days=365 * j), 20)
        f.loc[g.index, "U_m12"], f.loc[g.index, "N_m12"], f.loc[g.index, "L_m12"] = F.past_years(lambda j, mon=mon, y1=y1: mon(j) - y1(j)), F.past_years(mon), mon(1)
    return f


def krei_rows(k: pd.DataFrame) -> pd.DataFrame:
    k = k.copy()
    k["pub"] = pd.to_datetime(k["pub"])
    k = k[k.k.between(0, 2)]
    k["ship"] = k.ship.fillna(k.area)  # 과채는 다음 달 전망을 출하면적으로 낸다
    k["dprev"] = np.log(k.price / k.prev).where(lambda s: s.abs() < 1.2)
    k["dly"] = np.log(k.price / k.ly).where(lambda s: s.abs() < 1.5)
    return k


def pork_rows(csv: Path, index: Path, series: pd.DataFrame) -> pd.DataFrame:
    """축산관측(돼지) 월보의 도매가격 전망 범위(2차에서 모은 표)의 가운데 값. 직전 달·전년 같은 달 실제는 우리 경락가 줄에서 구한다."""
    o = pd.read_csv(csv)
    pub = {}
    for r in json.loads(index.read_text(encoding="utf8")):
        if r["item_CD"] == "OVR0000000017":
            t = pd.Timestamp(r["isrt_DT"])
            pub[str((t + pd.Timedelta(days=14)).to_period("M"))] = t.normalize()
    s = np.exp(series[series.key == "pork"].set_index("date").x)
    m = s.groupby(s.index.to_period("M")).mean()
    issue, goal = pd.PeriodIndex(o.issue, freq="M"), pd.PeriodIndex(o.month, freq="M")
    day = pd.to_datetime(o.issue.map(pub))
    part = np.exp(month_to_date(np.log(s))).reindex(day.fillna(s.index[0]), method="ffill").to_numpy()  # 직전 달이 안 끝났을 때 나온 호는 그날까지의 평균
    prev = np.where(day.dt.to_period("M").to_numpy() == (issue - 1).to_numpy(), part, m.reindex(issue - 1).to_numpy())
    out = pd.DataFrame({"item": "pork", "pub": o.issue.map(pub), "issue": o.issue, "goal": o.month, "k": [(b - a).n for a, b in zip(issue, goal)], "price": (o.low + o.high) / 2,
                        "prev": prev, "ly": m.reindex(goal - 12).to_numpy()})
    return out.dropna(subset=["pub"])


def krei_features(f: pd.DataFrame, k: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in f.groupby("key", sort=False):
        item = KREI.get(key)
        r = pd.DataFrame(index=g.index, columns=[*KCOLS, *[f"{c}_{t}" for c in TCOLS for t in F.TARGETS]], dtype=float)
        q = k[k["item"] == item] if item else k.iloc[:0]
        if len(q):
            pubs = np.sort(q["pub"].unique())
            at = np.searchsorted(pubs, g.date.to_numpy(), side="left") - 1  # 발표 다음 날부터
            ok = at >= 0
            issue_pub = pd.DatetimeIndex(pubs[np.maximum(at, 0)]).where(ok)
            age = (pd.DatetimeIndex(g.date) - issue_pub).days.to_numpy(dtype=float)
            use = ok & (age <= STALE)
            t = q.drop_duplicates(["pub", "k"]).set_index(["pub", "k"])
            get = lambda col, kk, t=t, issue_pub=issue_pub, g=g: t[col].reindex(pd.MultiIndex.from_arrays([issue_pub, np.broadcast_to(kk, len(g))])).to_numpy(dtype=float)
            issue = pd.PeriodIndex(pd.Series(q.drop_duplicates("pub").set_index("pub").issue.reindex(issue_pub).to_numpy()).fillna("1900-01"), freq="M")
            s = np.exp(series[series.key == key].set_index("date").x)
            mon = np.log(s.groupby(s.index.to_period("M")).mean())
            now = g.now.to_numpy()
            # 월보 달(issue)의 우리 가격 수준: 직전 달 월평균 + 비율, 전년 같은 달 월평균 + 비율의 평균
            unfinished = issue - 1 == pd.DatetimeIndex(g.date).to_period("M")
            a = np.where(unfinished, month_to_date(np.log(s)).reindex(pd.DatetimeIndex(g.date)).to_numpy(), mon.reindex(issue - 1).to_numpy()) + get("dprev", 0)
            b = mon.reindex(issue - 12).to_numpy() + get("dly", 0)
            imp = np.where(np.isfinite(a) & np.isfinite(b), (a + b) / 2, np.where(np.isfinite(a), a, b))
            ships = {j: np.where(use, get("ship", j), np.nan) for j in (0, 1, 2)}
            r["kr_age"], r["kr_dprev"], r["kr_dly"] = np.where(use, age, np.nan), np.where(use, get("dprev", 0), np.nan), np.where(use, get("dly", 0), np.nan)
            r["kr_ship0"], r["kr_ship1"], r["kr_imp0"] = ships[0], ships[1], np.where(use, imp - now, np.nan)
            base = pd.PeriodIndex(g.date, freq="M")
            season = {j: F.past_years(lambda y, j=j, mon=mon, issue=issue: mon.reindex(issue + j - 12 * y).to_numpy() - mon.reindex(issue - 12 * y).to_numpy()) for j in range(10)}
            for tname in F.TARGETS:
                goal = base + F.MONS[tname] if tname in F.MONS else pd.PeriodIndex(g.date + pd.Timedelta(days=F.DAYS.get(tname) or F.MID[tname]), freq="M")
                off = (goal.year - issue.year) * 12 + goal.month - issue.month
                r[f"kr_ship_t_{tname}"] = np.select([off == j for j in (0, 1, 2)], [ships[j] for j in (0, 1, 2)], np.nan)
                move = np.select([off == j for j in season], list(season.values()), np.nan)
                r[f"kr_imp_t_{tname}"] = np.where(use, imp + move - now, np.nan)
        out.append(r)
    return pd.concat(out).reindex(f.index)


VOL = {  # 줄 → 반입 물량 줄(품종이 나뉘지 않는 것은 품목 물량)
    **{k: k for k in ("onion", "yangbaechu", "carrot", "lettuce_red", "spinach", "daepa", "jjokpa", "cucumber_dadagi", "cucumber_chwi", "aehobak", "tomato", "pepper_cheongyang", "pepper_oimat", "pepper_green", "paprika",
                      "eggplant", "strawberry", "watermelon", "chamoe", "peach", "persimmon", "potato", "sweetpotato", "clove", "apple", "pear")},
    "lettuce_green": "lettuce_red", "cherry": "cherry", "cherry_daechu": "cherry", "cucumber_gasi": "cucumber_dadagi", "apple_rep": "apple", "apple_hongro": "apple", "apple_tsugaru": "apple", "pear_rep": "pear",
    "pear_wonhwang": "pear", "onion_new": "onion", **{f"baechu{x}": "baechu" for x in ("", "_spring", "_highland", "_fall", "_winter")}, **{f"radish{x}": "radish" for x in ("", "_spring", "_highland", "_fall", "_winter")},
    **{k: "citrus" for k in ("citrus", "citrus_noji", "citrus_siseol")}, **{k: "grape" for k in ("grape", "grape_shine", "grape_campbell", "grape_geobong")},
}
VLAG = 2  # 정산 자료는 다음 날 이후 올라오므로 이틀 전 값까지만 쓴다
VCOLS = ["vo_yoy7", "vo_yoy28", "vo_trend", "vo_price_gap3", "vo_price_gap7", "vo_fc_w", "vo_fc_m"]


def volume_features(f: pd.DataFrame, v: pd.DataFrame, arr: pd.DataFrame) -> pd.DataFrame:
    """가락 반입 물량(전년 대비, 최근 흐름), 정산 평균가와 조사가의 벌어짐(지난 60일의 평소 벌어짐을 뺀 값), 반입 예측(arrive9)의 전년 대비."""
    out = pd.DataFrame(index=f.index, columns=VCOLS, dtype=float)
    arr = {k: g for k, g in arr.groupby(["key", "target"])}
    for key, g in f.groupby("key", sort=False):
        q = v[v.key == VOL.get(key, "")]
        if q.empty:
            continue
        kg = np.log(q.set_index("date").kg)
        lp = np.log((q.set_index("date").amount / q.set_index("date").kg).where(lambda x: x > 0)).dropna()
        ma = {n: np.log(np.exp(kg).rolling(f"{n}D").mean()) for n in (7, 28)}
        day = pd.DatetimeIndex(g.date)
        at = lambda s, back=0, wait=7, day=day: F.before(s, day - pd.Timedelta(days=VLAG + back), wait)
        r = pd.DataFrame(index=g.index)
        r["vo_yoy7"], r["vo_yoy28"] = at(ma[7]) - at(ma[7], 364), at(ma[28]) - at(ma[28], 364)
        r["vo_trend"] = at(ma[7]) - at(ma[28])
        now = pd.Series(g.now.to_numpy(), index=day)
        for n in (3, 7):
            gap = pd.Series(at(lp.rolling(f"{n + 1}D").mean()) - now.to_numpy(), index=day)
            r[f"vo_price_gap{n}"] = (gap - gap.shift(1).rolling("60D", min_periods=15).mean()).to_numpy()
        for t, c in (("w", "vo_fc_w"), ("m1", "vo_fc_m")):
            a = arr.get((VOL[key], t))
            if a is not None:
                r[c] = at((a.set_index("date").model - a.set_index("date").last_year).dropna())
        out.loc[g.index, r.columns] = r.clip(-1.5, 1.5)
    return out


def fm_features(f: pd.DataFrame, fm: pd.DataFrame) -> pd.DataFrame:
    """경로를 날짜로 옮겨 대상마다 하나의 값(현재 가격 대비 로그 변화)으로. 계산하지 않은 날은 여드레 안의 앞 경로를 쓴다."""
    out = pd.DataFrame(index=f.index, columns=[f"fm_{t}" for t in F.TARGETS], dtype=float)
    steps = [c for c in fm if c[0] == "c" and c[1:].isdigit()]
    fm = fm.assign(date=pd.to_datetime(fm.date))
    for key, g in f.groupby("key", sort=False):
        p = fm[fm.key == key].sort_values("date")
        if p.empty:
            continue
        s = g.set_index("date").now
        day, base = pd.DatetimeIndex(p.date), s.reindex(p.date).to_numpy()
        path = p[steps].to_numpy() + base[:, None]  # 로그 수준
        at = day.searchsorted(g.date, side="right") - 1
        ok = (at >= 0) & ((pd.DatetimeIndex(g.date) - day[np.maximum(at, 0)]).days <= 8)
        rows = np.where(ok)[0]
        lev = {t: np.full(len(g), np.nan) for t in F.TARGETS}
        level = s.to_numpy()
        when = pd.DatetimeIndex(g.date)
        months = np.exp(s).groupby(s.index.to_period("M"))
        seen = pd.DataFrame({"sum": months.cumsum().to_numpy(), "n": months.cumcount().to_numpy() + 1})
        for i in rows:
            j, d0, d = at[i], day[at[i]], when[i]
            cal = pd.bdate_range(d0 + pd.Timedelta(days=1), periods=len(steps))
            v = path[j]
            k0 = cal.searchsorted(d, side="right")  # d 이후의 첫 걸음
            here = v[k0 - 1] if k0 > 0 else base[j]
            v, cal = v[k0:] + (level[i] - here) * 0.8 if k0 > 0 else v, cal[k0:]  # 사이에 움직인 만큼의 대부분을 옮긴다
            for t, h in F.DAYS.items():
                q = cal.searchsorted(d + pd.Timedelta(days=h))
                if q < len(v):
                    lev[t][i] = v[q]
            for t, n in F.AVGS.items():
                q = cal.searchsorted(d + pd.Timedelta(days=n), side="right")
                lev[t][i] = np.log(np.exp(v[:q]).mean()) if q else np.nan
            for t, m in F.MONS.items():
                goal = d.to_period("M") + m
                lo, hi = cal.searchsorted(goal.start_time), cal.searchsorted(goal.end_time, side="right")
                if goal.end_time.normalize() > cal[-1] + pd.Timedelta(days=3):
                    continue
                if m == 0:
                    lev[t][i] = np.log((seen["sum"][i] + np.exp(v[lo:hi]).sum()) / (seen.n[i] + hi - lo))
                elif hi > lo:
                    lev[t][i] = np.log(np.exp(v[lo:hi]).mean())
        for t in F.TARGETS:
            out.loc[g.index, f"fm_{t}"] = lev[t] - level
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pork-outlook", type=Path, required=True, help="raw/krei_pork_outlook/pork_outlook.csv")
    a = ap.parse_args()
    series = pd.read_parquet(a.r8 / "series8.parquet")
    old = pd.read_parquet(a.r8 / "frame8.parquet")  # 기상은 8차 표의 날짜별 값을 그대로 쓴다
    wx = old.filter(regex="^w_").groupby(old.date).first()
    F.weather = lambda _: wx
    f = F.build(series, pd.read_csv(a.r8 / "series_meta.csv"), a.r8).reset_index(drop=True)
    f = year_ahead(f, series)
    k = pd.concat([pd.read_csv(a.work / "krei9.csv"), pork_rows(a.pork_outlook, a.work / "krei" / "index.json", series)], ignore_index=True)
    f = f.join(krei_features(f, krei_rows(k), series))
    f = f.merge(pd.read_parquet(a.work / "auction9.parquet"), on=["key", "date"], how="left")
    if (a.work / "volume9.parquet").exists():
        f = f.join(volume_features(f, pd.read_parquet(a.work / "volume9.parquet"), pd.read_parquet(a.work / "arrive9.parquet")))
    if (a.work / "fm9.parquet").exists():
        f = f.join(fm_features(f, pd.read_parquet(a.work / "fm9.parquet")))
    f.to_parquet(a.work / "frame9.parquet")
    print(f.shape)
    print(f.groupby("key")[["kr_imp0", "kr_ship_t_m1", "kr_imp_t_m1", "au_gap7", *[c for c in f if c in ("fm_m1", "vo_yoy28", "vo_fc_m")]]].count().to_string())
