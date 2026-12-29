"""10차 채점: 기존 일곱 품목(제공 가격 기준)과 신규·품종 줄을 운영, 1~9차, 10차 모델 모두 같은 줄에서 견준다.

    python scripts/research/r10/score10.py --w <작업 폴더(r7,r8,r9,r10)> --period dev      # 개발 기간(정답 ~2021-12): choice10.csv(품목 × 기간별 최종 모델)를 정한다
    python scripts/research/r10/score10.py --w <작업 폴더> --period head                   # 계획을 커밋한 뒤 한 번. choice10.csv를 읽기만 한다

실전에서 그대로 다시 만들 수 있는 방법(SERVE)
  base   운영 화면의 예측(월) 또는 현재 가격(일)       last   base + 최근 가격이 벌어진 만큼의 절반(월만)
  c10    10차 핵심 모델 넷의 평균                       g10    축산만: c10과 축산 전용 모델 grp의 평균
  p10    두 달 뒤부터: 지난 다섯 해 성적으로 무게를 준 결합과 c10의 평균(9차 primary와 같은 식)
  o10    c10(축산은 g10)과 last의 평균(월만)
실전에서 못 만드는 연구 값(STUDY): prior(1~7차 최고), g8, g8b, r9, r9b, b10 = (c10·g10과 prior의 평균)
final10 = 개발 기간에서 가장 나았던 SERVE 방법. 차이가 1% 안이면 PREFER 순서의 앞의 것.
best9 = 1~9차 값 가운데 정답을 본 뒤 가장 낮은 것(10차에 불리한 비교).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import old8 as O
import score7 as S
import score9 as N9
from model10 import EXPERTS

NAME, SPAN, MON, PERIOD, SIMPLE = N9.NAME, N9.SPAN, N9.MON, N9.PERIOD, N9.SIMPLE
ape, judge, views = N9.ape, N9.judge, N9.views
E = list(EXPERTS)
SERVE_DAY, SERVE_MON = ["g10", "c10", "ma7", "season_half", "base"], ["o10", "g10", "p10", "c10", "last", "base"]
R19 = ["base", "prior", "r7_served", "g8", "g8b", "r9", "r9b"]  # 1~9차
OLD = ["onion", "bulb", "clove", "apple", "pear", "beef", "pork"]


def weighted(g: pd.DataFrame, mean: pd.Series) -> np.ndarray:
    """두 달 뒤부터 쓰는 결합 p10. 그해 1월 1일 전에 정답이 나온 최근 다섯 해의 줄별 성적으로 무게를 준다."""
    x = g[[*SIMPLE, *E]].assign(now=0.0, c10=mean)
    err = pd.DataFrame(np.abs(np.exp(x.sub(g.y, axis=0)) - 1), g.index)
    out, year = mean.copy(), g.date.dt.year
    for y in range(2017, int(year.max()) + 1):
        w, te = weights(err, g, mean, y), (year == y) & mean.notna()
        if w is not None and te.any():
            out[te] = apply_weights(x[te], w, g.key[te], mean[te])
    return out.to_numpy()


def weights(err: pd.DataFrame, g: pd.DataFrame, mean: pd.Series, y: int) -> pd.DataFrame | None:
    past = (g.known < pd.Timestamp(y, 1, 1)) & (g.date >= pd.Timestamp(y - 5, 1, 1)) & g.y.notna() & mean.notna()
    if not past.any():
        return None
    m = err[past].groupby(g.key[past]).mean()
    return np.exp(-8 * np.log(m.div(m.c10, axis=0)))


def apply_weights(x: pd.DataFrame, w: pd.DataFrame, key: pd.Series, mean: pd.Series) -> np.ndarray:
    w = w.reindex(key).fillna(0)[list(x.columns)].to_numpy()
    v = x.to_numpy(float)
    w = np.where(np.isfinite(v), w, 0)
    tot = w.sum(axis=1)
    return np.where(tot > 0, (mean + (w * np.nan_to_num(v)).sum(axis=1) / np.where(tot > 0, tot, 1)) / 2, mean)


def load(w: Path) -> pd.DataFrame:
    """walk(전문가 넷)와 grp를 합쳐 c10, g10, p10을 만든다. now 대비 로그 변화."""
    out = []
    for p in sorted((w / "r10/walk").glob("*.parquet")):
        d = pd.read_parquet(p)
        t = p.stem
        d["c10"] = d[E].mean(axis=1).where(d.lgb.notna())
        d["p10"] = weighted(d.assign(now=0.0), d.c10) if t in N9.LONG else d.c10
        g = pd.read_parquet(w / f"r10/grp/{t}.parquet", columns=["key", "date", "grp"])
        d = d.merge(g, on=["key", "date"], how="left")
        d["g10"] = np.where(d.grp.notna(), (d.c10 + d.grp) / 2, d.c10)
        out.append(d.drop(columns=[c for c in ("et",) if c in d]))
    return pd.concat(out, ignore_index=True)


def old_rows(w: Path, e: pd.DataFrame) -> pd.DataFrame:
    """기존 품목: 7~8차의 개별 줄(old_day, old_mon)에 9·10차 값을 붙인 하나의 표. 모두 로그 가격."""
    r9 = pd.read_parquet(w / "r9/pred9.parquet", columns=["key", "date", "target", "now", "r9"])
    back = {v: k for k, v in O.DAY.items()}
    d = pd.read_parquet(w / "r8/old_day.parquet")
    d["date"] = pd.to_datetime(d.date)
    for src, cols in ((r9, ["r9"]), (e, ["c10", "g10", "ma7", "season_half"])):
        q = src[src.target.isin(back)][["key", "date", "target", *cols]]
        d = d.merge(q.assign(target=q.target.map(back)).rename(columns={"key": "item"}), on=["item", "date", "target"], how="left")
        d[cols] = d[cols].add(d.now, axis=0)
    d["base"], d["view"], d["name"] = d.now, "all", d.target.map(S.DAY_NAME)
    d["on"], d["origin"] = d.date.dt.day, d.date
    m = pd.read_parquet(w / "r8/old_mon.parquet")
    m7 = pd.read_parquet(w / "r7/mon7_pred.parquet", columns=["item", "origin", "k", "f_last"]).drop_duplicates(["item", "origin", "k"])
    m = m.merge(m7, on=["item", "origin", "k"], how="left")
    m["last"] = m.base + 0.5 * m.f_last.fillna(0).where(m.comparable.astype(bool), 0)
    none = pd.DataFrame(columns=["rep", "key", "date", "goal", "t8"])
    tr = N9.add_t9(pd.read_parquet(w / "r8/trans8.parquet"))
    tr["t8"] = tr.t9
    ask = m[["item", "month", "on", "origin", "k", "goal"]]
    m["r9"] = O.month_pred(ask, r9.assign(g8=r9.r9), tr).g8.to_numpy()
    for c in ("c10", "g10", "p10"):
        m[c] = O.month_pred(ask, e[["key", "date", "target", "now"]].assign(g8=e[c]), none).g8.to_numpy()  # 품종이 바뀌는 달은 실전에서 만들 수 없어 last로 둔다
    m["o10"] = (m.g10 + m["last"]) / 2
    m["name"], m["now"], m["date"] = m.k.map(S.MON_NAME), np.nan, pd.to_datetime(m.origin)
    a = pd.concat([d, m], ignore_index=True)
    a["has10"] = a.g10.notna()
    a["r9"] = a.r9.fillna(a.prior)
    for c in ("c10", "g10", "p10", "o10", "ma7", "season_half"):
        a[c] = a[c].fillna(a["last"]).fillna(a.base) if c in a else np.nan
    a["r9b"] = (a.r9 + a.prior) / 2
    a["b10"] = np.where(a.has10, (a.g10 + a.prior) / 2, a.prior)
    return a.dropna(subset=["actual", "prior"])


def old_views(g: pd.DataFrame, mon: bool, name: str) -> dict[str, pd.DataFrame]:
    if not mon:
        return {"all": g}
    out = {"all": g, "eom": g[g.on == g.groupby("month").on.transform("max")], "d23": g[g.on == 23]}
    return out | ({f"d{x}": g[g.on == x] for x in (5, 10, 15, 20, 25)} if name == "NM" else {})


def choose(m: dict[str, float], prefer: list[str]) -> str:
    low = min(m.values())
    return next(c for c in prefer if c in m and m[c] <= low * 1.01)


def old_table(a: pd.DataFrame, period: str, choice: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    side = "head" if period == "head" else "other"
    rows, meth, picks = [], [], []
    for (item, name), g in a[a.period == side].groupby(["item", "name"], sort=False):
        mon = name in ("NM", "M3", "M6")
        prefer = [c for c in (SERVE_MON if mon else SERVE_DAY) if not (c in ("g10",) and item not in ("beef", "pork")) and not (c == "p10" and name == "NM")]
        for view, q in old_views(g, mon, name).items():
            if q.block.nunique() < 8:
                continue
            cands = [c for c in dict.fromkeys([*R19, *prefer, "b10"]) if q[c].notna().all()]
            mape = {c: float(ape(q[c], q.actual).mean()) for c in cands}
            meth += [{"item": item, "target": name, "view": view, "method": c, "mape": v, "n": len(q)} for c, v in mape.items()]
            if period == "dev" and view == "all":
                picks.append({"key": item, "target": name, "final": choose({c: mape[c] for c in prefer}, prefer), "blocks": q.block.nunique(), "covered_pct": q.has10.mean() * 100, **{f"dev_{c}": mape[c] for c in prefer}})
            pick = (choice.set_index(["key", "target"]).final.get((item, name), prefer[0]) if choice is not None else picks[-1]["final"])
            best = min((c for c in R19 if c in mape), key=mape.get)
            j = judge(q.assign(y=q.actual, now_level=0.0), pick, best)
            rows.append({"item": item, "target": name, "view": view, "final": pick, "best9": best, "oper_mape": mape["base"], "prior_mape": mape["prior"], "r9_mape_": mape["r9"], "r9b_mape": mape["r9b"], "c10_mape": mape["c10"], "b10_mape": mape["b10"],
                         "covered_pct": q.has10.mean() * 100, **{k.replace("r9_mape", "final_mape").replace("best_mape", "best9_mape"): v for k, v in j.items()}})
    return pd.DataFrame(rows), pd.DataFrame(meth), pd.DataFrame(picks)


def pool_rows(w: Path, e: pd.DataFrame) -> pd.DataFrame:
    p9 = pd.read_parquet(w / "r9/pred9.parquet", columns=["key", "date", "target", "r9"])
    p8 = pd.read_parquet(w / "r8/pred8.parquet", columns=["key", "date", "target", *N9.R8])
    e = e[e.target.isin(NAME)].merge(p9, on=["key", "date", "target"], how="left").merge(p8, on=["key", "date", "target"], how="left")
    e["now_level"], e["now"], e["base"] = e.now, 0.0, 0.0
    end = (e.date + pd.to_timedelta(e.target.map(SPAN).fillna(0), unit="D")).dt.to_period("M")
    ahead = e.target.map(MON).fillna(0).astype(int)
    e["block"] = pd.PeriodIndex.from_ordinals(end.dt.year.to_numpy() * 12 + end.dt.month.to_numpy() - 1 + ahead.to_numpy() - 1970 * 12, freq="M").astype(str)
    return e


def pool_table(e: pd.DataFrame, period: str, choice: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lo, hi = PERIOD[period]
    e = e[(e.block >= lo) & (e.block <= hi) & e.y.notna() & e.c10.notna() & e.r9.notna()]
    rows, meth, picks = [], [], []
    prefer = ["g10", "p10", "c10", "season_half"]
    for (key, t), g in e.groupby(["key", "target"], sort=False):
        use = [c for c in prefer if not (c == "g10" and g["cat"].iat[0] != "live") and not (c == "p10" and t not in N9.LONG)]
        for view, q in views(g, t).items():
            if len(q) < 20 or q.block.nunique() < 8:
                continue
            prev = [c for c in [*SIMPLE, *N9.R8, "r9"] if q[c].notna().mean() > 0.9]
            c = q.dropna(subset=[x for x in prev])
            if len(c) < 20:
                continue
            mape = {x: float(ape(c[x], c.y).mean()) for x in dict.fromkeys([*prev, *use, *E])if c[x].notna().all()}
            meth += [{"key": key, "target": NAME[t], "view": view, "method": x, "mape": v, "n": len(c)} for x, v in mape.items()]
            if period == "dev" and view == "all":
                picks.append({"key": key, "target": NAME[t], "final": choose({x: mape[x] for x in use if x in mape}, use), "blocks": c.block.nunique(), "covered_pct": 100.0, **{f"dev_{x}": mape[x] for x in use if x in mape}})
            pick = choice.set_index(["key", "target"]).final.get((key, NAME[t]), use[0]) if choice is not None else (picks[-1]["final"] if picks and picks[-1]["key"] == key and picks[-1]["target"] == NAME[t] else use[0])
            best = min(prev, key=mape.get)
            simple = min((x for x in prev if x in SIMPLE), key=mape.get)
            j = judge(c, pick, best)
            rows.append({"key": key, "kind": c.kind.iat[0], "target": NAME[t], "view": view, "final": pick, "best9": best, "simple": simple, "simple_mape": mape[simple], "now_mape": mape.get("now"), "r9_mape_": mape.get("r9"), "c10_mape": mape["c10"],
                         **{k.replace("r9_mape", "final_mape").replace("best_mape", "best9_mape"): v for k, v in j.items()}})
    return pd.DataFrame(rows), pd.DataFrame(meth), pd.DataFrame(picks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--period", choices=("dev", "head"), required=True)
    a = ap.parse_args()
    out, dev = a.w / "r10", a.period == "dev"
    e = load(a.w)
    if not dev:
        e.to_parquet(out / "pred10.parquet")
    if dev:
        e = e[e.date < "2022-01-01"]
    old, pl = old_rows(a.w, e), pool_rows(a.w, e)
    if dev:
        old = old[old.block < "2022-01"]
    ch = None if dev else pd.read_csv(HERE / "choice10.csv")
    o, om, op = old_table(old, a.period, None if dev else ch[ch.space == "old"])
    p, pm, pp = pool_table(pl, a.period, None if dev else ch[ch.space == "pool"])
    if dev:
        pd.concat([op.assign(space="old"), pp.assign(space="pool")]).round(3).to_csv(HERE / "choice10.csv", index=False)
    else:
        old.drop(columns=["month", "view", "g8b", "p_up", "p_dn", "g8s"], errors="ignore").to_parquet(out / "old10_pred.parquet")
    for t, idc in ((o, "item"), (p, "key")):
        k = t[idc] + "|" + t.target + "|" + t["view"]
        main = ((t["view"] == "all") & t.target.isin(["D7", "D30", "M3", "M6"])) | ((t["view"] == "d23") & (t.target == "NM"))
        t["holm_p"] = k.map(S.holm(dict(zip(k[main], t.p[main]))))
    for n, t in (("old", o), ("old_methods", om), ("pool", p), ("pool_methods", pm)):
        t.round(4).to_csv(out / f"{a.period}10_{n}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    print(o[o["view"].isin(["all", "d23"])][["item", "target", "view", "blocks", "final", "oper_mape", "best9", "best9_mape", "r9_mape_", "c10_mape", "b10_mape", "final_mape", "gain_pct", "ci_low", "ci_high", "decision"]].round(2).to_string())
    q = p[p["view"] == "all"].copy()
    q["rel9"], q["rels"] = q.final_mape / q.r9_mape_, q.final_mape / q.simple_mape
    print(q.groupby("target")[["rel9", "rels"]].agg(["mean", "median"]).round(3).to_string())
    print(q.groupby(["target", "final"]).size().unstack(fill_value=0).to_string())
