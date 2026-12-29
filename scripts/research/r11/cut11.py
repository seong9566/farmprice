"""돼지 부위별 다음 달 도매가: 10차 c10, 10차 ECM을 독립 모델로, 11차 구조식(행동 비대칭·재고)을 같은 줄에서 견준다. 23일 오전 9시(그날 경락가를 모름)도 따로 낸다.

    python scripts/research/r11/cut11.py --until 2023-12 --out cut_dev     # 고르는 기간(정답 2021-08~2023-12). 2024-01부터는 계획 커밋 뒤에만 연다

기준: 공개 지연은 10차와 같다(주 값 9일, 달 값 10일). 기준일 셋: 23일 9시 전(22일까지의 거래), 23일(그날 경락가 포함, 10차 방식), 말일.
방법
  c10, ecm        10차 값 그대로 다시 계산
  st              구조식: 다음 달 부위 가격 변화 = 경락가 변화(다음 달·이번 달·지난달, 오를 때와 내릴 때 따로) + 벌어짐 되돌림 + 계절. 부위 전체 계수에 부위별 몫을 약하게 더한다.
                  배울 때는 실제 다음 달 경락가, 예측할 때는 10차 경락가 전망을 넣는다.
  st_sym          오를 때와 내릴 때를 나누지 않은 것(행동 비대칭을 뺀 비교)
  st_stock        st + 두 달 전에 공개된 부위별 재고의 평소 대비(국내산)
  on              그날까지 정답이 나온 최근 12달 성적으로 무게를 준 결합(season, mix, ecm, st). 정답을 미리 보지 않는다
  eq              ecm과 st와 mix의 평균
  st_know         다음 달 경락가를 안다고 치면(한계선, 실전에서 못 만듦)
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r10")]
import cut10 as K
import data11 as D

VIEWS = {"23일 9시": 22, "23일": 23, "말일": 31}


def carcass_fc() -> pd.DataFrame:
    e = pd.read_parquet(D.W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "g10"], filters=[("key", "==", "pork")])
    e["v"] = e.now + e.g10
    return e.pivot(index="date", columns="target", values="v")[["d7", "d14", "d30", "m0", "m1", "m3", "m6"]].sort_index()


def marks(car: pd.Series) -> pd.DatetimeIndex:
    d = car.index[car.index >= "2021-01-01"]
    s, m = pd.Series(d, d), d.to_period("M")
    out = {*d[d.day_of_week == 0]}
    for b in VIEWS.values():
        out |= set(s[d.day <= b].groupby(m[d.day <= b]).max())
    return pd.DatetimeIndex(sorted(out))


def _walk(f):
    return K.walk(f)


def daily_car() -> pd.Series:
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    return s[s.key == "pork"].set_index("date").x.sort_index()


def base_table(until: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    week, month = K.load(D.W / "r10/parts.csv")
    car = daily_car()
    f = K.frame(week, month, car, carcass_fc(), marks(car))
    f = f[f.target.isin(["m0", "m1"])].copy()
    f.loc[f.goal > until, "y"] = np.nan
    with ProcessPoolExecutor(2) as ex:
        r = pd.concat(ex.map(_walk, [f[f.target == t] for t in ("m0", "m1")]), ignore_index=True)
    return K.ecm(r, month, car), month, car


def stocks() -> pd.DataFrame:
    s = pd.read_csv(D.W / "raw/kmta/pork_stock.csv")
    s = s[s.origin == "국내산"]
    p = np.log(s.assign(m=pd.PeriodIndex(s.month, freq="M")).pivot_table(index="m", columns="part", values="ton").clip(lower=10))
    dev = p - (p.shift(12) + p.shift(24)) / 2
    for c in ("항정살", "가브리살", "갈매기살"):
        dev[c] = dev["기타"]
    return dev


COLS = {"st": ["up", "dn", "u0", "l0", "d1", "gap", "sea"], "st_sym": ["dn_all", "d0", "d1", "gap", "sea"], "st_stock": ["up", "dn", "u0", "l0", "d1", "gap", "sea", "stk"]}


def ridge(a, y, z, alpha):
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ y)
    return z @ w


def structure(r: pd.DataFrame, month: pd.DataFrame, car: pd.Series, own: float = 0.35, alpha: float = 6.0) -> pd.DataFrame:
    a = np.log(np.exp(car).groupby(car.index.to_period("M")).mean())
    st, parts = stocks(), list(month.columns)
    q = r[r.target == "m1"].set_index(["date", "part"]).sort_index()
    m0 = r[r.target == "m0"].set_index(["date", "part"]).sort_index()
    out, cache = [], {}

    def feats(p, k, pk, ak, a1, a2, nxt, lev, top, sea):
        d0 = ak - a1
        return {"up": max(nxt - ak, 0), "dn": min(nxt - ak, 0), "dn_all": nxt - ak, "u0": max(d0, 0), "l0": min(d0, 0), "d0": d0, "d1": a1 - a2, "gap": pk - np.polyval(lev, ak), "sea": sea, "stk": np.nan_to_num(st[p].get(k - 1, np.nan)) if p in st else 0.0}

    for d in q.index.get_level_values(0).unique():
        c = d.to_period("M")
        top = c - 1 if d >= (c - 1).end_time.normalize() + pd.Timedelta(days=K.MONTH_LAG) else c - 2
        if top not in cache:
            rows, levs = [], {}
            for p in parts:
                x = month[p].dropna()[:top]
                if len(x) < 24:
                    continue
                w = x[-48:]
                levs[p] = lev = np.polyfit(a.reindex(w.index), w, 1) if a.reindex(w.index).std() > 0 else np.array([1.0, 0.0])
                levs[p] = lev = np.array([0.5 * lev[0] + 0.5 * 0.6, 0.0])
                lev[1] = (w - lev[0] * a.reindex(w.index)).mean()
                cs = a - a.shift(1)
                for k in x.index[3:-1]:
                    if k + 1 not in x.index:
                        continue
                    # 계절: 경락가로 설명되지 않는 그 달의 평소 움직임(그 전 해들)
                    sea = K.season(x[:k], k, k + 1) - 0.6 * K.season(a[:k], k, k + 1)
                    rows.append({"part": p, "y": x[k + 1] - x[k], "k": k, **feats(p, k, x[k], a[k], a[k - 1], a[k - 2], a[k + 1], lev, top, sea)})
            cache[top] = (pd.DataFrame(rows), levs)
        tr, levs = cache[top]
        if len(tr) < 100:
            continue
        ac_seen = float(np.log(np.exp(car[c.start_time:d]).mean())) if len(car[c.start_time:d]) else np.nan
        te = []
        for p in parts:
            if (d, p) not in q.index or (d, p) not in m0.index or p not in levs:
                continue
            row, z0 = q.loc[(d, p)], m0.loc[(d, p)]
            ak = row.car + z0.exp if np.isfinite(z0.exp) else ac_seen
            nx = row.car + row.exp if np.isfinite(row.exp) else ak + K.season(a[:c - 1], c, c + 1)
            x = month[p].dropna()[:top]
            sea = K.season(x, c, c + 1) - 0.6 * K.season(a[:c - 1], c, c + 1)
            for kind, nn in (("", nx), ("_know", a.get(c + 1, np.nan))):
                te.append({"date": d, "part": p, "kind": kind, "pk": z0["mix"], **feats(p, c, z0["mix"], ak, a.get(c - 1, np.nan), a.get(c - 2, np.nan), nn, levs[p], top, sea)})
        if not te:
            continue
        te = pd.DataFrame(te)
        sc = tr.groupby("part").y.apply(lambda v: v.abs().mean()).clip(lower=0.003)
        ps = sorted(tr.part.unique())
        age = np.exp(-np.array([(top - k).n for k in tr.k]) / 36.0)
        for name, cols in COLS.items():
            def mat(t):
                z = t[cols].fillna(0).to_numpy() / t.part.map(sc).to_numpy()[:, None]
                hot = np.column_stack([(t.part == p).to_numpy(float) for p in ps])
                return np.column_stack([z, *[own * z * hot[:, [i]] for i in range(len(ps))]])
            w = np.sqrt(age)[:, None]
            te[name] = te.pk + ridge(mat(tr) * w, (tr.y / tr.part.map(sc)).clip(-5, 5).to_numpy() * w[:, 0], mat(te), alpha) * te.part.map(sc).to_numpy()
        n = te[te.kind == ""].set_index(["date", "part"])[list(COLS)]
        n["st_know"] = te[te.kind == "_know"].set_index(["date", "part"]).st
        out.append(n)
    return q.join(pd.concat(out)).reset_index()


POOL = ["season", "mix", "ecm", "st"]


def online(v: pd.DataFrame, eta: float = 1.0) -> np.ndarray:
    """같은 기준일 종류에서, 그날까지 달 값이 공개된 최근 12달의 부위 전체 평균 오차로 무게를 정한다."""
    e = np.abs(np.expm1(v[POOL].sub(v.actual, axis=0))) * 100
    out = np.full(len(v), np.nan)
    for d in v.date.unique():
        i = (v.date == d).to_numpy()
        past = ((v.known <= d) & (v.date > d - pd.Timedelta(days=430))).to_numpy() & e.notna().all(axis=1).to_numpy()
        w = np.exp(-eta * e[past].mean().to_numpy()) if past.sum() >= 30 else np.ones(len(POOL))
        x = v.loc[i, POOL].to_numpy(float)
        ww = np.where(np.isfinite(x), w, 0)
        out[i] = (np.nan_to_num(x) * ww).sum(1) / ww.sum(1)
    return out


def views(q: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, b in VIEWS.items():
        v = K.view(q, b).copy()
        v["view"] = name
        v["eq"] = v[["ecm", "st", "mix"]].mean(axis=1)
        v["on"] = online(v)
        out.append(v)
    return pd.concat(out, ignore_index=True)


SHOW = ["last", "season", "mix", "ecm", "c10", "st", "st_sym", "st_stock", "eq", "on", "st_know"]


def score(v: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    z = v[(v.goal >= lo) & (v.goal <= hi)].dropna(subset=["actual", "ecm", "st"])
    rows = []
    for name, g in z.groupby("view", sort=False):
        for p, h in [("5부위", g[g.part.isin(K.FIVE)]), ("10부위", g), *g.groupby("part")]:
            rows.append({"view": name, "part": p, "n": len(h), "months": h.goal.nunique(), **{c: float(K.ape(h[c], h.actual).mean()) for c in SHOW}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2023-12")
    ap.add_argument("--lo", default="2021-08")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = D.W / f"r11/cut_base_{a.until}.parquet"  # 10차 재계산은 오래 걸려 한 번만
    r, month, car = base_table(a.until) if not keep.exists() else (pd.read_parquet(keep), K.load(D.W / "r10/parts.csv")[1], daily_car())
    r.to_parquet(keep)
    v = views(structure(r, month[month.index <= a.until], car))
    v.to_parquet(D.W / f"r11/{a.out}_pred.parquet")
    t = score(v, a.lo, a.until)
    t.to_csv(D.W / f"r11/{a.out}.csv", index=False)
    print(t.round(2).to_string())
