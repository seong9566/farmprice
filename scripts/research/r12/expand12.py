"""품목·품종·등급·지역 줄 확장. 1~11차의 63개 줄에 없던 줄을 모아 하나의 모델로 예측한다.

    python scripts/research/r12/expand12.py      # r12/expand12_{series,pred,score,items}

줄: aT 일별 도매가의 새 품목(상품), 기존 품목의 중품, 다섯 도시별(상품), 축평원 등급별·시장별 경락가.
기준일 23일 오전 9시(22일까지)와 월·목(단기)의 줄만 쓴다. 해마다 1월 1일 다시 배우고, 정답이 확정된 줄만 쓴다.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from common12 import OUT, RAW, ape, boot

sys.path[:0] = [str(Path(__file__).parents[1] / n) for n in ("r8", "r3", "r2")]
from series8 import S as OLD

warnings.filterwarnings("ignore")
CITY = {"1101": "서울", "2100": "부산", "2200": "대구", "2401": "광주", "2501": "대전"}
TOP, MID = ("상품", "M과", "L과"), ("중품", "S과")
MIN_DAYS = 700                                   # 이보다 짧으면 준비 단계


def city_mean(t: pd.DataFrame) -> pd.Series:
    t = t.reindex(columns=list(CITY)).ffill(limit=5)
    return t.mean(axis=1).where(t.notna().sum(axis=1) >= 3)


def kamis() -> tuple[dict, list]:
    d = pd.read_parquet(OUT / "kamis_all.parquet", columns=["exmn_ymd", "sgg_cd", "item_nm", "vrty_nm", "grd_nm", "unit", "unit_sz", "exmn_dd_cnvs_avg_prc"])
    d["date"] = pd.to_datetime(d.exmn_ymd)
    d["v"] = np.log(pd.to_numeric(d.exmn_dd_cnvs_avg_prc, errors="coerce").where(lambda s: s > 0))
    known = {(v[0], n) for v in OLD.values() for n in v[2]}
    old_items = {v[0] for v in OLD.values()}
    out, meta = {}, []
    for (it, vr, gr), g in d.dropna(subset=["v"]).groupby(["item_nm", "vrty_nm", "grd_nm"]):
        if g.date.max() < pd.Timestamp("2026-06-01"):
            continue                              # 조사가 끝난 품종
        t = g.pivot_table(index="date", columns="sgg_cd", values="v")
        s = city_mean(t).dropna()
        kind = "기존 품종의 아래 등급" if (it, vr) in known and gr in MID else None if (it, vr) in known else "새 품목" if it not in old_items else "새 품종"
        if kind:
            nm = f"{it} {vr} {gr}"
            meta.append((nm, it, vr, gr, "다섯 도시 평균", kind, len(s), s.index.min(), s.index.max()))
            out[nm] = s
        if (it, vr) in known and gr in TOP and len(s) >= MIN_DAYS:
            for c in CITY:
                if c in t and t[c].notna().sum() >= MIN_DAYS:
                    nm = f"{it} {vr} {gr} {CITY[c]}"
                    z = t[c].dropna()
                    meta.append((nm, it, vr, gr, CITY[c], "도시별", len(z), z.index.min(), z.index.max()))
                    out[nm] = z
    return out, meta


def meat() -> tuple[dict, list]:
    import livestock_r3 as L3
    from live12_model import GR, wide

    out, meta = {}, []
    for i, ko in (("beef", "한우 거세"), ("pork", "돼지 탕박")):
        f = RAW / "ekape_auction_recent" / i
        o = wide(f, i)
        for g in GR[i]:
            s = (o.price + o[f"gap_{g}"]).dropna()
            nm = f"{ko} {g}등급"
            meta.append((nm, ko, "", g, "전국", "축산 등급별", len(s), s.index.min(), s.index.max()))
            out[nm] = s
        d = L3.raw(f)
        e = d[d.gradeNm == "등외제외"].set_index("date")
        for c in [c for c in e if c.startswith("c_") and c.endswith("Amt") and "Tot" not in c]:
            p, n = pd.to_numeric(e[c], errors="coerce"), pd.to_numeric(e[c[:-3] + "Cnt"], errors="coerce")
            s = np.log(p.where((p > 0) & (n >= 20))).dropna()
            if len(s) >= 300 and s.index.max() > pd.Timestamp("2026-10-01"):
                nm = f"{ko} 시장 {c[2:-3]}"
                meta.append((nm, ko, "", "전체", c[2:-3], "축산 시장별", len(s), s.index.min(), s.index.max()))
                out[nm] = s
    return out, meta


def rows(nm: str, s: pd.Series) -> pd.DataFrame:
    s = s[~s.index.duplicated(keep="last")].sort_index()
    day = pd.date_range(s.index.min(), s.index.max() + pd.Timedelta(days=62))
    f = s.reindex(day)
    a = f.ffill(limit=10)
    x = pd.DataFrame({"now": a}, day)
    for k in (1, 3, 7, 14, 30, 60, 90):
        x[f"chg{k}"] = a - a.shift(k)
    for k in (7, 30, 90, 365):
        x[f"vs{k}"] = a - a.rolling(k, min_periods=max(3, k // 4)).mean()
    x["vol"] = a.diff().rolling(30, min_periods=10).std()
    P = np.exp(f)
    y = {"d7": f.bfill(limit=3).shift(-7), "d30": f.bfill(limit=3).shift(-30)}
    mth = P.groupby(P.index.to_period("M")).agg(["mean", "size", "count"])
    mm = np.log(mth["mean"].where(mth["count"] >= (8 if len(s) > 60 else 8)))
    x["y_d7"], x["y_d30"] = y["d7"] - x.now, y["d30"] - x.now
    pm = pd.PeriodIndex(day, freq="M")
    x["y_m1"] = mm.reindex(pm + 1).to_numpy() - x.now
    x["k_d7"], x["k_d30"] = day + pd.Timedelta(days=11), day + pd.Timedelta(days=34)
    x["k_m1"] = ((pm + 1).to_timestamp(how="end").normalize() + pd.Timedelta(days=1)).to_numpy()
    # 제철: 지난 해들의 같은 때(±10일) 변화. 정답이 확정된 해만
    doy = np.minimum(day.dayofyear, 365)
    for t in ("d7", "d30", "m1"):
        v = x[f"y_{t}"].to_numpy()
        g = pd.DataFrame({"yr": day.year, "doy": doy, "v": v}).pivot_table(index="doy", columns="yr", values="v").reindex(range(1, 366))
        sm = pd.concat([g, g, g]).rolling(21, center=True, min_periods=3).mean().iloc[365:730]
        ex = sm.T.expanding(min_periods=2).mean().shift(1).T                # 지난해까지
        last = {"d7": 11, "d30": 34, "m1": 62}[t]                           # 해를 넘는 정답은 아직 모를 수 있어 연말 며칠은 한 해 더 뒤로
        z = ex.stack().rename("u")
        x[f"u_{t}"] = z.reindex(pd.MultiIndex.from_arrays([doy, day.year])).to_numpy()
        early = (doy <= last + 21)
        ex2 = sm.T.expanding(min_periods=2).mean().shift(2).T.stack()
        w = ex2.reindex(pd.MultiIndex.from_arrays([doy, day.year])).to_numpy()
        x.loc[early, f"u_{t}"] = w[early]
    x["sin"], x["cos"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    x["dom"], x["left"] = day.day, day.days_in_month - day.day
    x["n"] = f.notna().rolling(60, min_periods=1).sum()
    x["key"], x["date"] = nm, day
    has = f.notna()
    sel = has & (day.dayofweek.isin([0, 3]))
    m22 = x[has & (day.day <= 22) & (day.day >= 12)].assign(m=pm[has & (day.day <= 22) & (day.day >= 12)]).drop_duplicates("m", keep="last").index
    x["v22"] = x.index.isin(m22)
    return x[sel | x["v22"]]


def main() -> None:
    a, m1 = kamis()
    b, m2 = meat()
    M = pd.DataFrame(m1 + m2, columns=["series", "item", "variety", "grade", "place", "kind", "days", "first", "last"])
    M["stage"] = np.where(M.days >= MIN_DAYS, "예측·채점", "준비 단계")
    a.update(b)
    d = pd.concat([rows(n, a[n]) for n in M.series[M.stage == "예측·채점"]], ignore_index=True)
    d["kid"] = d.key.astype("category").cat.codes
    F = [c for c in d if c not in ("key", "date", "now", "v22") and not c.startswith(("y_", "k_"))]
    out = []
    for t in ("d7", "d30", "m1"):
        q = d[d[f"y_{t}"].notna() | (d.date >= "2026-11-01")]
        if t == "m1":
            q = q[q.v22]
        for yr in range(2018, 2027):
            cut = pd.Timestamp(yr, 1, 1)
            tr = q[(q[f"k_{t}"] < cut) & q[f"y_{t}"].notna() & (q.date >= "2011-01-01")]
            te = q[(q.date >= cut) & (q.date < pd.Timestamp(yr + 1, 1, 1))]
            base = tr[f"u_{t}"].fillna(0) * 0.5
            mo = lgb.LGBMRegressor(objective="l1", n_estimators=250 if t != "m1" else 200, learning_rate=0.05, num_leaves=31, min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, verbose=-1, n_jobs=2, random_state=12)
            mo.fit(tr[F], tr[f"y_{t}"] - base)
            p = mo.predict(te[F]) + te[f"u_{t}"].fillna(0) * 0.5
            out.append(pd.DataFrame({"key": te.key, "date": te.date, "target": t, "now": te.now, "y": te[f"y_{t}"], "season": te[f"u_{t}"].fillna(0), "lgb": p}))
    p = pd.concat(out)
    p.to_parquet(OUT / "expand12_pred.parquet")
    p["goal"] = np.where(p.target == "m1", (p.date.dt.to_period("M") + 1).astype(str), (p.date + pd.to_timedelta(p.target.map({"d7": 7, "d30": 30, "m1": 0}), "D")).dt.strftime("%Y-%m"))
    h = p[p.y.notna() & p.goal.between("2022-01", "2026-11")].merge(M[["series", "kind", "item"]], left_on="key", right_on="series")
    for c, v in (("now", 0), ("season", h.season), ("lgb", h.lgb)):
        h["e_" + c] = ape(v, h.y)
    s = h.groupby(["target", "kind", "item", "key"]).agg(n=("y", "size"), months=("goal", "nunique"), now=("e_now", "mean"), season=("e_season", "mean"), lgb=("e_lgb", "mean")).reset_index()
    s = s[s.months >= 6]
    s["best"] = s[["now", "season", "lgb"]].idxmin(axis=1)
    s.to_csv(OUT / "expand12_items.csv", index=False)
    r = []
    for (t, k), g in [*h.groupby(["target", "kind"]), *((((t, "전체")), g) for t, g in h.groupby("target"))]:
        z = g.groupby("goal")[["e_now", "e_season", "e_lgb"]].mean()
        ref = "e_now" if z.e_now.mean() <= z.e_season.mean() else "e_season"
        lo, hi, pv = boot(z.index, z.e_lgb - z[ref])
        r.append({"target": t, "kind": k, "series": g.key.nunique(), "n": len(g), "months": len(z), "now": g.e_now.mean(), "season": g.e_season.mean(), "lgb": g.e_lgb.mean(), "simple_best": ref[2:], "gain_pct": (1 - z.e_lgb.mean() / z[ref].mean()) * 100, "ci_low": lo, "ci_high": hi, "p": pv})
    r = pd.DataFrame(r)
    r.to_csv(OUT / "expand12_score.csv", index=False)
    M.to_csv(OUT / "expand12_series.csv", index=False)
    old_items = {v[0] for v in OLD.values()}
    c = {"새 줄(예측·채점)": int((M.stage == "예측·채점").sum()), "새 줄(준비 단계)": int((M.stage == "준비 단계").sum()), "새 품목(예측·채점)": sorted(set(M.item[(M.kind == "새 품목") & (M.stage == "예측·채점")])), "새 품목(준비 단계만)": sorted(set(M.item[M.kind == "새 품목"]) - set(M.item[(M.kind == "새 품목") & (M.stage == "예측·채점")])), "기존 aT 품목 수": len(old_items)}
    (OUT / "expand12_count.json").write_text(json.dumps(c, ensure_ascii=False, indent=1))
    print(json.dumps(c, ensure_ascii=False)); print(M.groupby(["kind", "stage"]).size()); print(r.round(3).to_string())


if __name__ == "__main__":
    main()
