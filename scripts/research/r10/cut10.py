"""10차 부위별 도매가: 공개일을 지킨 주간 부분육 가격과 그날까지의 경락가로 7·14·30일 뒤 주, 이번 달, 다음 달, 3·6개월 뒤 달 평균을 맞힌다.

    python scripts/research/r10/cut10.py --parts parts.csv --series series8.parquet --out <10차 작업 폴더> [--until 2021-12] [--species beef --grade 1+]

그날 아는 것
  주 값: 주가 끝나고 9일 뒤부터(2026-12-29에 확인한 공개 지연). 말일에 이번 달 평균을 안다고 두지 않는다.
  월 값: 달이 끝나고 10일 뒤부터. 배우는 정답도 이 날이 지나야 쓴다.
  경락가: 그날까지. 경락가 전망: 10차 g10의 그날 예측(실전과 같음).
방법 (모두 로그 가격)
  last    마지막으로 아는 주의 가격 그대로               mtd    이번 달 가운데 아는 주들의 평균(없으면 last)
  pass    last + 경락가가 그 뒤 움직인 만큼의 전가 + 벌어짐 되돌림 + 계절 + 경락가 전망. 부위 전체를 함께 배운 릿지에 부위별 몫을 약하게 더한 것
  passn   경락가 전망을 뺀 pass               mix    pass, passn, 계절 반영(sea)의 평균
  ecm     다음 달만: 9차 avg9와 같은 월 단위 식. 다만 이번 달 값을 안다고 두지 않고 그날의 이번 달 예상(mix의 m0)을 넣는다
  c10     다음 달은 mix와 ecm의 평균, 나머지는 mix (주 후보)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

WEEK_LAG, MONTH_LAG = 9, 10
FIVE = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]
SPAN = {"w7": 7, "w14": 14, "w30": 30}
MON = {"m0": 0, "m1": 1, "m3": 3, "m6": 6}
TARGETS = (*SPAN, *MON)
FEAT = ["dcar", "dcar1", "gap", "mom", "sea", "exp"]
LEAST = 150
NEED = {"w7": 10, "w14": 10, "w30": 10, "m0": 5, "m1": 5, "m3": 9, "m6": 9}  # 배우는 데 필요한 서로 다른 정답 기간 수


def day_series(week: pd.Series) -> pd.Series:
    """주 가격(색인=월요일)을 끝난 날 색인으로."""
    return week.set_axis(week.index + pd.Timedelta(days=6)).sort_index()


def season(month: pd.Series, t: pd.Period, goal: pd.Period) -> float:
    """t달에서 goal달까지의 지난 해들 평균 움직임. t 이전에 끝난 해만 쓰고, 해가 적을수록 0 쪽으로 줄인다."""
    k, v = (goal - t).n, []
    for y in range(1, 9):
        a, b = month.get(t - 12 * y), month.get(t - 12 * y + k)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and t - 12 * y + k < t:
            v.append(b - a)
    return float(np.sum(v) / (len(v) + 2)) if v else 0.0


def frame(week: pd.DataFrame, month: pd.DataFrame, car: pd.Series, car_fc: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """week: 월요일 × 부위(로그), month: 달 × 부위(로그), car: 일별 경락가(로그), car_fc: 날짜 × (m0,m1,m3,m6,d7,d14,d30) 경락가 전망(로그 수준)."""
    c7 = np.log(np.exp(car).rolling("7D").mean())
    cw = np.log(np.exp(car).groupby((car.index - pd.to_timedelta(car.index.day_of_week, unit="D")).normalize()).mean())  # 주(월요일)별 경락가
    rows = []
    for part in week.columns:
        w, m = week[part].dropna(), month[part].dropna()
        cwp = cw.reindex(w.index)
        mar = (w - cwp).rolling(52, min_periods=20).mean()
        ends = w.index + pd.Timedelta(days=6)
        for d in days:
            i = ends.searchsorted(d - pd.Timedelta(days=WEEK_LAG), side="right") - 1
            if i < 8 or (d - ends[i]).days > 30:
                continue
            j = c7.index.searchsorted(d, side="right") - 1
            if j < 0 or (d - c7.index[j]).days > 6:
                continue
            last, t = w.iloc[i], d.to_period("M")
            f = car_fc.index.searchsorted(d, side="right") - 1
            fc = car_fc.iloc[f] if f >= 0 and (d - car_fc.index[f]).days <= 6 else None
            inm = w.iloc[: i + 1][(w.index[: i + 1] + pd.Timedelta(days=3)).to_period("M") == t]
            mm = m[m.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=MONTH_LAG) <= d]
            base = {"part": part, "date": d, "last": last, "n_in": len(inm), "mtd": inm.mean() if len(inm) else last, "dcar": c7.iloc[j] - cwp.iloc[i], "dcar1": cwp.iloc[i] - cwp.iloc[i - 2],
                    "gap": (last - cwp.iloc[i]) - mar.iloc[i], "mom": last - w.iloc[i - 4:i].mean(), "car": c7.iloc[j]}
            for tg in TARGETS:
                if tg in SPAN:
                    goal = d + pd.Timedelta(days=SPAN[tg])
                    ws = (goal - pd.Timedelta(days=goal.day_of_week)).normalize()
                    y, known, name = w.get(ws, np.nan), ws + pd.Timedelta(days=6 + WEEK_LAG), str(ws.date())
                    frac = (goal - d).days / 30.4
                    sea, fcx = season(m, t, t + 1) * frac, {"w7": "d7", "w14": "d14", "w30": "d30"}[tg]
                else:
                    g = t + MON[tg]
                    y, known, name = m.get(g, np.nan), g.end_time.normalize() + pd.Timedelta(days=MONTH_LAG), str(g)
                    sea, fcx = season(mm, t, g), tg
                e = fc[fcx] - c7.iloc[j] if fc is not None and np.isfinite(fc[fcx]) else np.nan
                ref = (len(inm) * base["mtd"] + (4.35 - min(len(inm), 4.35)) * last) / max(4.35, len(inm)) if tg == "m0" else last  # 이번 달은 이미 아는 주의 몫을 빼고 배운다
                rows.append({**base, "last": ref, "target": tg, "goal": name, "known": known, "y": y - ref, "sea": sea if tg != "m0" else 0.0, "exp": e})
    return pd.DataFrame(rows)


def fit(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], alpha: float = 10.0, own: float = 0.35) -> np.ndarray:
    """부위 전체 계수 + 부위별 몫(own만큼 줄인 열로 넣어 더 세게 당김). 정답은 부위마다 평소 움직임으로 나눈다."""
    s = a.groupby("part").y.apply(lambda v: v.abs().mean()).clip(lower=0.003)
    parts = sorted(a.part.unique())

    def x(d):
        z = d[cols].fillna(0).to_numpy() / d.part.map(s).to_numpy()[:, None]
        hot = np.column_stack([(d.part == p).to_numpy(float) for p in parts])
        return np.column_stack([z, *[own * z * hot[:, [i]] for i in range(len(parts))], own * hot])

    m = Ridge(alpha=alpha).fit(x(a), (a.y / a.part.map(s)).clip(-6, 6))
    return m.predict(x(b)) * b.part.map(s).to_numpy()


def walk(f: pd.DataFrame, first: str = "2021-07") -> pd.DataFrame:
    """달마다 그달 1일까지 공개된 정답만으로 다시 배운다."""
    out = []
    f = f.assign(om=f.date.dt.to_period("M"))
    for tg, g in f.groupby("target", sort=False):
        for m in sorted(g.om[g.om >= first].unique()):
            te = g[g.om == m].copy()
            a = g[(g.known <= m.start_time) & g.y.notna()]
            for name, cols in (("pass", FEAT), ("passn", FEAT[:-1])):
                q = a.dropna(subset=["exp"]) if name == "pass" else a
                te[name] = te["last"] + fit(q, te, cols) if len(q) >= LEAST and q.goal.nunique() >= NEED[tg] else np.nan
            te["pass"] = te["pass"].where(te.exp.notna())
            out.append(te)
    r = pd.concat(out, ignore_index=True)
    r["season"] = r["last"] + r.sea
    r["mix"] = r[["pass", "passn", "season"]].mean(axis=1).where(r.passn.notna(), r.season)
    r["actual"] = r["last"] + r.y
    return r


def ecm(r: pd.DataFrame, month: pd.DataFrame, car: pd.Series) -> pd.DataFrame:
    """다음 달 평균을 월 단위 식으로. 배우는 줄은 발행일에 공개된 달만, 이번 달의 부위 가격과 경락가는 그날의 예상으로 채운다."""
    a = np.log(np.exp(car).groupby(car.index.to_period("M")).mean())
    q = r[r.target == "m1"].set_index(["part", "date"])
    m0, out = r[r.target == "m0"].set_index(["part", "date"]), {}
    cache = {}
    for (part, d), row in q.iterrows():
        c = d.to_period("M")
        top = c - 1 if d >= (c - 1).end_time.normalize() + pd.Timedelta(days=MONTH_LAG) else c - 2  # 공개된 마지막 달
        if (part, top) not in cache:
            p = month[part].dropna()[:top]
            z = pd.DataFrame({"p": p, "a": a.reindex(p.index)}).dropna()
            if len(z) < 30:
                cache[part, top] = None
            else:
                lev = np.polyfit(z.a, z.p, 1)
                full = p.reindex(pd.period_range(p.index[0], top, freq="M"))
                al = a.reindex(full.index)
                x = pd.DataFrame({"d0": al - a.reindex(full.index - 1).to_numpy(), "d1": a.reindex(full.index - 1).to_numpy() - a.reindex(full.index - 2).to_numpy(), "gap": full - np.polyval(lev, al)})
                x["sa"] = [season(a, k, k + 1) for k in full.index]
                y = full.shift(-1) - full
                w = x.assign(y=y).dropna()
                cache[part, top] = (lev, Ridge(alpha=0.02).fit(w[["d0", "d1", "gap", "sa"]], w.y)) if len(w) >= 24 else None
        if cache[part, top] is None or (part, d) not in m0.index:
            continue
        lev, reg = cache[part, top]
        pc, ec = m0.at[(part, d), "mix"], m0.at[(part, d), "exp"]
        seen = np.log(np.exp(car[c.start_time:d]).mean())
        ac = row.car + ec if np.isfinite(ec) else seen
        nxt = row.car + row.exp - ac if np.isfinite(row.exp) else np.nan
        z = {"d0": ac - a.get(c - 1, np.nan), "d1": a.get(c - 1, np.nan) - a.get(c - 2, np.nan), "gap": pc - np.polyval(lev, ac)}
        sea = season(a[: c - 1], c, c + 1)
        got = [pc + reg.predict(pd.DataFrame([{**z, "sa": s}]))[0] for s in (sea, nxt if np.isfinite(nxt) else sea) if np.isfinite([*z.values(), s]).all()]
        if got:
            out[part, d] = np.mean([*got, pc + season(month[part].dropna()[:top], c, c + 1)])
    e = pd.Series(out, dtype=float)
    r = r.copy()
    r["ecm"] = np.where(r.target == "m1", e.reindex(pd.MultiIndex.from_frame(r[["part", "date"]])).to_numpy(), np.nan) if len(e) else np.nan
    r["c10"] = np.where(r.target == "m1", r[["mix", "ecm"]].mean(axis=1), r.mix)
    return r


def marks(car: pd.Series, first: str = "2021-01-01") -> pd.DatetimeIndex:
    """배우고 채점하는 발행일: 월요일마다, 매달 23일(또는 그 앞 마지막 거래일), 말일의 마지막 거래일."""
    d = car.index[car.index >= first]
    s, m = pd.Series(d, d), d.to_period("M")
    return pd.DatetimeIndex(sorted({*d[d.day_of_week == 0], *s[d.day <= 23].groupby(m[d.day <= 23]).max(), *s.groupby(m).max()}))


def view(r: pd.DataFrame, base: int) -> pd.DataFrame:
    q = r[r.date.dt.day <= base]
    return q[q.date == q.groupby(q.date.dt.to_period("M")).date.transform("max")]


def ape(p, y) -> pd.Series:
    return pd.Series(np.abs(np.exp(np.asarray(p, float) - np.asarray(y, float)) - 1) * 100)


def load(parts: Path, species: str = "pork", grade: str = "all") -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(parts, dtype={"grade": str})
    d = d[(d.species == species) & (d.grade == grade)].drop_duplicates(["part", "freq", "start"], keep="last")
    w = d[d.freq == "W"].assign(k=lambda x: pd.to_datetime(x.start)).pivot(index="k", columns="part", values="won")
    m = d[d.freq == "M"].assign(k=lambda x: pd.PeriodIndex(x.start.str[:7], freq="M")).pivot(index="k", columns="part", values="won")
    return np.log(w), np.log(m[m.index < pd.Timestamp.now().to_period("M")])


def month_frame(month: pd.DataFrame, car: pd.Series, car_fc: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """주간 값이 짧은 한우용: 공개된 마지막 달(끝나고 10일 뒤)에서 목표 달까지의 움직임. 칸 이름은 frame과 같아 walk를 그대로 쓴다."""
    a = np.log(np.exp(car).groupby(car.index.to_period("M")).mean())
    c7, rows = np.log(np.exp(car).rolling("7D").mean()), []
    for part in month.columns:
        m = month[part].dropna()
        mar = (m - a.reindex(m.index)).rolling(24, min_periods=10).mean()
        for d in days:
            t = d.to_period("M")
            top = t - 1 if d >= (t - 1).end_time.normalize() + pd.Timedelta(days=MONTH_LAG) else t - 2
            if top not in m.index:
                continue
            j, f = c7.index.searchsorted(d, side="right") - 1, car_fc.index.searchsorted(d, side="right") - 1
            if j < 0 or (d - c7.index[j]).days > 6:
                continue
            fc = car_fc.iloc[f] if f >= 0 and (d - car_fc.index[f]).days <= 6 else None
            base = {"part": part, "date": d, "last": m[top], "n_in": 0, "mtd": m[top], "dcar": c7.iloc[j] - a.get(top, np.nan), "dcar1": a.get(top, np.nan) - a.get(top - 1, np.nan), "gap": m[top] - a.get(top, np.nan) - mar.get(top, np.nan),
                    "mom": m[top] - m.reindex([top - 1, top - 2, top - 3]).mean(), "car": c7.iloc[j]}
            for tg, k in MON.items():
                g = t + k
                e = fc[tg] - c7.iloc[j] if fc is not None and np.isfinite(fc[tg]) else np.nan
                rows.append({**base, "target": tg, "goal": str(g), "known": g.end_time.normalize() + pd.Timedelta(days=MONTH_LAG), "y": m.get(g, np.nan) - m[top], "sea": season(m[:top], top, g), "exp": e})
    return pd.DataFrame(rows)


def carcass_fc(w: Path, item: str) -> pd.DataFrame:
    """실전과 같은 경락가 전망: 10차 g10(전문가 넷과 축산 전용의 평균)."""
    out = {}
    for t in ("d7", "d14", "d30", "m0", "m1", "m3", "m6"):
        e = pd.read_parquet(w / f"walk/{t}.parquet", columns=["key", "date", "now", "lgb", "lgbr", "rid", "krid"])
        e = e[e.key == item].merge(pd.read_parquet(w / f"grp/{t}.parquet", columns=["key", "date", "grp"]), on=["key", "date"], how="left").set_index("date")
        c = e[["lgb", "lgbr", "rid", "krid"]].mean(axis=1)
        out[t] = e.now + ((c + e.grp) / 2).fillna(c)
    return pd.DataFrame(out).sort_index()


def table(r: pd.DataFrame, five: list[str]) -> pd.DataFrame:
    rows = []
    for vname, q in {"23일": view(r, 23), "말일": view(r, 31), "월요일": r[r.date.dt.day_of_week == 0]}.items():
        q = q.dropna(subset=["actual"])
        for grp, g in {"주요": q[q.part.isin(five)], "전체": q}.items():
            for tg, h in g.groupby("target", sort=False):
                rows.append({"view": vname, "parts": grp, "target": tg, "n": len(h), "goals": h.goal.nunique(), **{c: ape(h[c], h.actual).mean() for c in ("last", "mtd", "season", "passn", "pass", "mix", "ecm", "c10")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--series", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="walk/, grp/가 있는 10차 작업 폴더")
    ap.add_argument("--until", default="2026-11", help="이 달 뒤의 정답은 보지 않는다")
    ap.add_argument("--species", choices=("pork", "beef"), default="pork")
    ap.add_argument("--grade", default="all")
    a = ap.parse_args()
    week, month = load(a.parts, a.species, a.grade)
    s = pd.read_parquet(a.series)
    car = s[s.key == a.species].set_index("date").x.sort_index()
    fc = carcass_fc(a.out, a.species)
    if a.species == "pork":
        f = frame(week, month, car, fc, marks(car))
    else:
        d = marks(car, "2019-09-01")
        f = month_frame(month, car, fc, d[d.day_of_week != 0].union(view(pd.DataFrame({"date": d}), 23).date).union(view(pd.DataFrame({"date": d}), 31).date))
    f.loc[f.goal.str[:7] > a.until, "y"] = np.nan
    r = ecm(walk(f), month, car)
    tag = "" if a.species == "pork" else f"_beef{a.grade}"
    r.to_parquet(a.out / f"cut10{tag}_{a.until}.parquet")
    t = table(r, FIVE if a.species == "pork" else sorted(month.columns)[:99])
    t.round(4).to_csv(a.out / f"cut10{tag}_{a.until}_scores.csv", index=False)
    print(t.round(2).to_string())
