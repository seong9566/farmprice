"""실패 원인 분석(H3): 큰 오차가 왜 났는지 아홉 가지로 나누고, 그 원인을 되먹이면 다음 예측이 나아지는지 잰다.

    python scripts/research/r13/failure13.py label      # failure13_{NM,D30}.parquet, failure13_share.csv, failure13_lift.csv
    python scripts/research/r13/failure13.py risk       # 큰 오차가 날 날을 미리 알아보기 -> failure13_risk.csv, failure13_shap.csv
    python scripts/research/r13/failure13.py feedback   # 원인별 되먹임 -> failure13_feedback.csv

진단은 정답과 그 뒤의 자료를 본다(사후). 되먹임과 위험 예측은 그날까지 공개된 것만 쓴다.
원인 표시는 '함께 나타난 증거'다. 반사실(그 조건을 바꾸면 오차가 줄어드는가)로 확인한 것은 미래 변수·모델 선택·모델 구조 셋뿐이고,
나머지는 시기가 겹친 것이라 인과로 읽지 않는다. 그래서 큰 오차가 아닌 날에도 같은 표시가 얼마나 붙는지(배수)를 함께 적는다.
"""

from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from common13 import A, B, KO, OUT, SIX, W, ape, holm, judge
from experts13 import MEM, OLD, POOL, feedback
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

D = pd.Timedelta(days=1)
CAUSE = ["데이터 품질", "데이터 부족", "외부 충격", "당시 알 수 없었던 사건", "시장 구조 변화", "미래 변수 예측 실패", "잘못된 모델 선택", "모델 구조 문제", "원인 불명"]


def events() -> pd.DataFrame:
    f = pd.concat([pd.read_csv(W / f"factors/{n}.csv") for n in ("disease", "policy")])
    f = f[f["item"].isin(["pork", "beef", "all"])].copy()
    f["at"] = pd.to_datetime(f.known)                                  # 알려진 날(그달 1일로 두면 일어나기 전에 켜진다)
    f = f[~f.factor.str.contains("야생")]
    return f[["item", "factor", "at"]].drop_duplicates()


def load(t: str) -> tuple[pd.DataFrame, list[str]]:
    d = pd.read_parquet(OUT / f"final_{t}.parquet")
    d["date"] = pd.to_datetime(d.date)
    if t == "D30":                                                     # 날마다의 예측은 서로 겹친다. 주마다 하나(수요일 뒤 첫 날)
        d = d.assign(_w=d.date.dt.to_period("W")).drop_duplicates(["item", "_w"]).drop(columns="_w")
    d = d[d.goal.between(A[0], B[1])].sort_values(["item", "date"]).reset_index(drop=True)
    cols = [c for c in [*POOL, *OLD, *MEM] if c in d]
    d["err"] = ape(d.r13, d.actual)
    d["res"] = d.actual - d.r13
    return d, cols


def label(t: str) -> pd.DataFrame:
    d, cols = load(t)
    d = d[d.actual.notna()].reset_index(drop=True)
    s = pd.read_parquet(OUT / "series13.parquet")
    s = {k: g.set_index("date").x.dropna().sort_index() for k, g in s.groupby("key")}
    ev, br = events(), pd.read_csv(OUT / "regime13_break.csv", parse_dates=["break", "alarm"])
    sp = pd.read_parquet(OUT / "spike_30.parquet", columns=["key", "date", "p_at_up", "p_at_dn", "sea_at_up", "sea_at_dn"]).rename(columns={"key": "item"})
    d = pd.merge_asof(d.sort_values("date"), sp.astype({"item": str}).sort_values("date"), on="date", by="item", tolerance=7 * D)
    st = pd.read_parquet(OUT / f"state13_path_{'m1' if t == 'NM' else 'd30'}.parquet", columns=["key", "date", "y", "direct", "perfect", "s_true", "s_pred"]).rename(columns={"key": "item"})
    st["cf"] = np.where(st.y.notna(), ape(st.direct, st.y) - ape(st.perfect, st.y), np.nan)
    st["st_err"] = (st.s_true - st.s_pred).abs()
    d = pd.merge_asof(d.sort_values("date"), st[["item", "date", "cf", "st_err"]].astype({"item": str}).sort_values("date"), on="date", by="item", tolerance=7 * D)
    d = d.sort_values(["item", "date"]).reset_index(drop=True)
    P = d[cols].to_numpy(float)
    E = np.abs(np.expm1(P - d.actual.to_numpy()[:, None])) * 100
    out = []
    for i, g in d.groupby("item", sort=False):
        x = s.get(f"{i}_rep" if t == "NM" and i in ("apple", "pear") else i)
        ix = g.index.to_numpy()
        thr = g.err.quantile(0.75)
        for j, r in zip(ix, g.itertuples()):
            end = pd.Period(r.goal, "M").end_time.normalize() if t == "NM" else r.date + 30 * D
            f = {"item": i, "date": r.date, "goal": r.goal, "err": r.err, "res": r.res, "big": bool(r.err >= max(thr, 2.0))}
            past = x[:r.date] if x is not None else None
            win = x[r.date:end] if x is not None else None
            # 데이터 품질: 기준일의 값이 닷새 넘게 묵었거나, 그날 값만 앞뒤 값에서 튄 경우
            stale = (r.date - past.index[-1]).days if past is not None and len(past) else 99
            nb = x[r.date - 8 * D:r.date + 8 * D] if x is not None else []
            vol = float(past.diff().tail(60).std()) if past is not None and len(past) > 30 else np.nan
            odd = len(nb) > 5 and len(past) and abs(past.iloc[-1] - nb.median()) > max(4 * vol, 0.03) and abs(nb.iloc[-1] - nb.iloc[0]) < abs(past.iloc[-1] - nb.median()) / 2
            # 기준일과 목표일 사이에 조사가 열흘 넘게 끊긴 경우(사과·배가 햇품종으로 바뀌는 때). 앞뒤 값이 다른 품종이다
            span = x[r.date - 5 * D:end + 7 * D] if x is not None else pd.Series(dtype=float)
            cutoff = bool(len(span) > 1 and span.index.to_series().diff().max() > pd.Timedelta(days=12))
            f["switch"] = cutoff
            sr = span[:r.known - D]                                        # 정답이 공개된 날까지 본 값만
            f["rt_switch"] = bool(len(sr) > 1 and sr.index.to_series().diff().max() > pd.Timedelta(days=12))
            f["rt_stale"] = bool(stale > 5 or odd)
            f["데이터 품질"] = bool(stale > 5 or odd or cutoff)
            ok = np.isfinite(P[j])
            f["데이터 부족"] = bool(ok.sum() < 0.6 * np.median(np.isfinite(P[ix]).sum(1)))
            e = ev[ev["item"].eq(i) & (ev["at"] >= r.date - 45 * D) & (ev["at"] <= end)]
            f["외부 충격"], f["shock"] = bool(len(e)), "; ".join(sorted(set(e.factor)))[:80]
            # 발행 뒤에 시작한 급한 움직임인데 급등락 확률이 평소의 1.5배에 못 미친 경우
            w7 = (win - win.shift(5)).abs().max() if win is not None and len(win) > 6 else np.nan
            up = r.res > 0
            p, sea = (r.p_at_up, r.sea_at_up) if up else (r.p_at_dn, r.sea_at_dn)
            f["당시 알 수 없었던 사건"] = bool(np.isfinite(w7) and np.isfinite(vol) and w7 > 3 * vol * np.sqrt(5) and p < 1.5 * max(sea, 0.02))
            f["시장 구조 변화"] = bool(((br["item"] == i) & (br["break"] >= r.date - 60 * D) & (br["break"] <= end)).any())
            f["rt_break"] = bool(((br["item"] == i) & (br.alarm >= r.date - 60 * D) & (br.alarm < r.known)).any())   # 그날까지 실제로 울린 구조 변화 경보(헛경보 포함)
            f["cf_state"] = r.cf
            f["미래 변수 예측 실패"] = bool(np.isfinite(r.cf) and r.cf >= 0.25 * r.err and r.cf > 0.5)
            # 잘못된 모델 선택: 그때까지 성적이 가장 좋던 셋 가운데 오차가 절반 이하인 것이 있었나
            h = ix[(d.known.to_numpy()[ix] < np.datetime64(r.date))][-36:]
            f["잘못된 모델 선택"], f["better"] = False, ""
            if len(h) >= 12:
                q = np.nanmean(np.where(np.isfinite(E[h]), E[h] - np.nanmedian(E[h], 1, keepdims=True), np.nan), 0)
                q = np.where(ok, q, np.inf)
                top = np.argsort(q)[:3]
                b = top[np.nanargmin(E[j][top])]
                f["잘못된 모델 선택"], f["better"], f["cf_model"] = bool(E[j][b] <= 0.5 * r.err), cols[b], r.err - E[j][b]
                last = d.res.to_numpy()[h[-3:]]
                f["cf_bias"] = r.err - ape(r.r13 + 0.5 * last.mean(), r.actual)
            one = np.mean(np.sign(d.actual[j] - P[j][ok]) == np.sign(r.res)) >= 0.9          # 값이 있는 전문가만 센다
            f["모델 구조 문제"] = bool(one and f.get("cf_bias", 0) >= 0.25 * r.err)            # 전문가 거의 모두가 같은 쪽으로 틀리고, 앞선 치우침을 반영하면 줄었을 오차
            f["one_side"] = bool(one)
            out.append(f)
    o = pd.DataFrame(out)
    o["원인 불명"] = ~o[CAUSE[:-1]].any(axis=1)
    o["cause"] = [next(c for c in CAUSE if r[c]) for _, r in o.iterrows()]
    # 되먹임에 쓰는 원인: 사후 표시 둘(변화점, 목표일 뒤까지 본 조사 끊김)을 정답 공개일까지 알 수 있던 것으로 바꾼다
    q = o.assign(**{"데이터 품질": o.rt_stale | o.rt_switch, "시장 구조 변화": o.rt_break})
    q["원인 불명"] = ~q[CAUSE[:-1]].any(axis=1)
    o["cause_rt"] = [next(c for c in CAUSE if r[c]) for _, r in q.iterrows()]
    o.to_parquet(OUT / f"failure13_{t}.parquet")
    return o


def summary() -> None:
    share, lift = [], []
    for t in ("NM", "D30"):
        o = label(t)
        for per, v in (("전체", o), ("2022~2026", o[o.goal >= B[0]])):
            for i, g in [("여섯 품목", v), *v.groupby("item")]:
                b = g[g.big]
                for c in CAUSE:
                    share.append({"target": t, "period": per, "item": i, "cause": c, "primary_n": int((b.cause == c).sum()), "primary_pct": (b.cause == c).mean() * 100, "any_pct": b[c].mean() * 100, "ok_any_pct": g[~g.big][c].mean() * 100, "lift": b[c].mean() / max(g[~g.big][c].mean(), 1e-3), "mean_err": b[b.cause == c].err.mean()})
        v = o[o.goal >= B[0]]
        print(t, "큰 오차", int(v.big.sum()), "건, 원인별 비율과 배수")
    r = pd.DataFrame(share)
    r.to_csv(OUT / "failure13_share.csv", index=False)
    print(r[(r.period != "전체") & (r["item"] == "여섯 품목")].round(2).to_string())


SIG = ["stale", "vol", "spread", "p_up", "p_dn", "state2", "brk", "last_err", "bias", "shock", "month_err", "mem_sd", "mem_dist"]


def signals(t: str) -> pd.DataFrame:
    """발행일에 아는 것만으로 만든 위험 신호."""
    o = pd.read_parquet(OUT / f"failure13_{t}.parquet")
    d, cols = load(t)
    d = d.merge(o[["item", "date", *CAUSE, "cause", "cause_rt", "big"]], on=["item", "date"], how="left")
    sp = pd.read_parquet(OUT / "spike_30.parquet", columns=["key", "date", "p_in_up", "p_in_dn"]).rename(columns={"key": "item", "p_in_up": "p_up", "p_in_dn": "p_dn"})
    rg = pd.read_parquet(OUT / "regime13.parquet", columns=["item", "date", "p2"]).rename(columns={"p2": "state2"})
    mm = pd.read_parquet(OUT / f"memory_{'m1' if t == 'NM' else 'd30'}.parquet", columns=["key", "date", "own_sd", "own_dist"]).set_axis(["item", "date", "mem_sd", "mem_dist"], axis=1)
    br = pd.read_csv(OUT / "regime13_break.csv", parse_dates=["alarm"]).dropna(subset=["alarm"])
    d = d.sort_values("date")
    for q in (sp, rg, mm):
        d = pd.merge_asof(d, q.astype({"item": str}).sort_values("date"), on="date", by="item", tolerance=14 * D)
    fr = pd.read_parquet(OUT / "frame13.parquet", columns=["key", "date", "vol30"]).rename(columns={"key": "item", "vol30": "vol"})
    d = pd.merge_asof(d, fr.astype({"item": str}).sort_values("date"), on="date", by="item", tolerance=14 * D)
    d["spread"] = d[cols].std(axis=1)
    d["stale"] = 0.0
    ev = events()
    d["shock"] = [int(((ev["item"] == r["item"]) & (ev["at"] <= r.date) & (ev["at"] >= r.date - 60 * D)).any()) for _, r in d.iterrows()]
    d["brk"] = [int(((br["item"] == r["item"]) & (br.alarm <= r.date) & (br.alarm >= r.date - 60 * D)).any()) for _, r in d.iterrows()]
    d = d.sort_values(["item", "date"]).reset_index(drop=True)
    d["last_err"], d["bias"], d["month_err"], d["thr"] = np.nan, np.nan, np.nan, np.nan
    for _, g in d.groupby("item"):
        k, dt, e, r = g.known.to_numpy(), g.date.to_numpy(), g.err.to_numpy(), g.res.to_numpy()
        mo = pd.PeriodIndex(g.goal, freq="M").month.to_numpy()
        for n, j in enumerate(g.index):
            h = np.flatnonzero((k[:n] < dt[n]) & np.isfinite(e[:n]))
            if len(h) >= 12:
                d.loc[j, ["last_err", "bias", "thr"]] = [e[h[-3:]].mean(), abs(r[h[-3:]].mean()) * 100, np.quantile(e[h], 0.75)]
                s = h[mo[h] == mo[n]]
                d.loc[j, "month_err"] = e[s].mean() if len(s) else e[h].mean()
    d["target"] = (d.err >= d.thr).where(d.err.notna() & d.thr.notna())
    return d


def risk() -> None:
    rows, shap = [], []
    for t in ("NM", "D30"):
        d = signals(t)
        d = d[d.thr.notna()].copy()
        F = [c for c in SIG if c != "stale"]
        for i in SIX:
            d[f"is_{i}"] = (d["item"] == i).astype(int)
        G = [*F, *[f"is_{i}" for i in SIX]]
        d["p"] = np.nan
        for y in range(2019, 2027):
            z = d.date.dt.year == y
            a = d[(d.known < pd.Timestamp(y, 1, 1)) & d.target.notna()]
            mu, sd = a[G].mean(), a[G].std().replace(0, 1)
            q = lambda v: ((v[G] - mu) / sd).clip(-4, 4).fillna(0)
            m = LogisticRegression(C=0.1, max_iter=500).fit(q(a), a.target.astype(int))
            n = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.03, num_leaves=7, min_child_samples=40, reg_lambda=20, verbose=-1, num_threads=1, random_state=13).fit(a[G], a.target.astype(int))
            d.loc[z, "p"] = (m.predict_proba(q(d[z]))[:, 1] + n.predict_proba(d.loc[z, G])[:, 1]) / 2
            if y >= 2022:
                c = np.abs(n.predict(d.loc[z, G], pred_contrib=True))[:, :-1].mean(0)
                shap += [{"target": t, "year": y, "signal": g, "mean_abs_shap": v} for g, v in zip(G, c)]
        v = d[d.p.notna() & d.target.notna() & (d.goal >= B[0])]
        hi = v.p >= v.p.quantile(0.9)
        rows.append({"target": t, "n": len(v), "base_pct": v.target.mean() * 100, "auc": roc_auc_score(v.target.astype(int), v.p), "auc_vol_only": roc_auc_score(v.target.astype(int), v.vol.fillna(v.vol.median())), "pr_auc": average_precision_score(v.target.astype(int), v.p), "top10_hit_pct": v[hi].target.mean() * 100, "top10_err": v[hi].err.mean(), "rest_err": v[~hi].err.mean()})
        d.to_parquet(OUT / f"failure13_risk_{t}.parquet")
    pd.DataFrame(rows).to_csv(OUT / "failure13_risk.csv", index=False)
    s = pd.DataFrame(shap).groupby(["target", "signal"]).mean_abs_shap.mean().reset_index().sort_values(["target", "mean_abs_shap"], ascending=[True, False])
    s.to_csv(OUT / "failure13_shap.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), "\n", s[~s.signal.str.startswith("is_")].round(3).to_string())


def back() -> None:
    """모든 실패를 되먹이기 / 원인이 '모델 구조·모델 선택'인 실패만 / 뜻밖의 사건·충격을 뺀 실패만 되먹이기. 세기와 반감기는 2021년까지로 정한다."""
    rows = []
    for t in ("NM", "D30"):
        d = signals(t)
        ways = {"모든 실패": None, "모델 탓만": d.cause_rt.isin(["모델 구조 문제", "잘못된 모델 선택", "원인 불명"]), "충격 뺀 것": ~d.cause_rt.isin(["외부 충격", "당시 알 수 없었던 사건", "데이터 품질", "시장 구조 변화"])}
        for w, need in ways.items():
            best = None
            for half in (3, 12, 36):
                for lam in (0.3, 0.6, 1.0):
                    p = pd.Series(np.nan, d.index)
                    for _, g in d.groupby("item"):
                        p[g.index] = feedback(g, g.r13.to_numpy(float), half, lam, need=None if need is None else need[g.index].to_numpy(bool))
                    a = d.goal.between(*A) & d.actual.notna()
                    s = pd.Series(ape(p[a], d.actual[a]), d.index[a]).groupby(d["item"][a]).mean().div(d[a].groupby("item").err.mean()).mean()
                    if best is None or s < best[0]:
                        best = (s, half, lam, p)
            for i, g in [("여섯 품목", d), *d.groupby("item")]:
                v = g[g.goal.between(*B) & g.actual.notna()]
                rows.append({"target": t, "way": w, "half": best[1], "lam": best[2], "dev_rel": best[0] * 100, "item": i, **judge(best[3][v.index], v.r13, v.actual, v.goal)})
        # 큰 오차 위험이 클 때 전문가 가운데 값 쪽으로 물러서기
        q = pd.read_parquet(OUT / f"failure13_risk_{t}.parquet", columns=["item", "date", "p"])
        d = d.merge(q, on=["item", "date"], how="left")
        cols = [c for c in [*POOL, *OLD] if c in d]
        w = ((d.p.fillna(0) - 0.25) / 0.5).clip(0, 0.5)
        d["cand"] = d.r13 * (1 - w) + d[cols].median(axis=1) * w
        for i, g in [("여섯 품목", d), *d.groupby("item")]:
            v = g[g.goal.between(*B) & g.actual.notna()]
            rows.append({"target": t, "way": "위험할 때 가운데 값으로", "half": np.nan, "lam": np.nan, "dev_rel": np.nan, "item": i, **judge(v.cand, v.r13, v.actual, v.goal)})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r.to_csv(OUT / "failure13_feedback.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("label", "risk", "feedback"))
    {"label": summary, "risk": risk, "feedback": back}[ap.parse_args().cmd]()
