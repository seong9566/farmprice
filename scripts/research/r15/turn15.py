"""D. 명절(H5), 회복 시점, 고점·저점, 사건 때의 움직임. -> holiday15.csv, holiday15_curve.csv, recover15.csv, turn15.csv, turn15_dur.csv, turn15_pred.parquet

    python turn15.py holiday | recover | turn
"""

import sys

import numpy as np
import pandas as pd
from common15 import (
    CHUSS,
    OUT,
    SEOLS,
    W,
    ape,
    boot,
    holm,
    judge,
    log,
)

SIXK = {"onion": "양파", "clove": "깐마늘", "apple_rep": "사과", "pear_rep": "배", "beef": "한우", "pork": "돼지"}
D = pd.Timedelta(days=1)


def series() -> dict[str, pd.Series]:
    """모든 날에 채운 일별 로그 가격(열흘까지는 앞 값으로)."""
    d = pd.read_parquet(W / "r13/series13.parquet", columns=["key", "date", "x"])
    out = {}
    for k, g in d.groupby(d.key.astype(str)):
        s = g.set_index("date").x.sort_index()
        out[k] = s.reindex(pd.date_range(s.index[0], s.index[-1])).ffill(limit=10)
    return out


def holiday() -> None:
    """명절 45일 앞부터 하루 앞까지의 날(닷새 간격)에서 7·14·30일 뒤 값(그날까지의 7일 평균)을 맞힌다. 계절 움직임을 '달력 같은 날짜'와 '명절까지 남은 날수가 같은 날'로 각각 지난 다섯 해에서 구한다."""
    S, rows, cur = series(), [], []
    for i, s in S.items():
        w = s.rolling(7, min_periods=5).mean()
        for fn, F in (("설", SEOLS), ("추석", CHUSS)):
            F = [f for f in F if 2010 <= f.year <= 2026]
            for f in F:
                for r in range(-45, 0, 5):
                    o = f + r * D
                    if o not in w.index or not np.isfinite(s.get(o, np.nan)):
                        continue
                    for k in (7, 14, 30):
                        y = w.get(o + k * D, np.nan)
                        cal, hol = [], []
                        for g in F:
                            if g < f and (f.year - g.year) <= 5:
                                a, b = g + r * D, o.replace(year=o.year - (f.year - g.year)) if not (o.month == 2 and o.day == 29) else None
                                hol.append(w.get(a + k * D, np.nan) - w.get(a, np.nan))
                                if b is not None:
                                    cal.append(w.get(b + k * D, np.nan) - w.get(b, np.nan))
                        cal, hol = np.array(cal, float), np.array(hol, float)
                        if np.isfinite(cal).sum() < 3 or np.isfinite(hol).sum() < 3 or not np.isfinite(y) or not np.isfinite(w[o]):
                            continue
                        rows.append({"item": i, "명절": fn, "해": f.year, "goal": f"{f.year}-{'01' if fn == '설' else '09'}", "r": r, "k": k, "now": w[o], "y": y, "cal": w[o] + np.nanmean(cal), "hol": w[o] + np.nanmean(hol)})
            for r in range(-60, 61, 2):
                v = [w.get(f + r * D, np.nan) - w.get(f - 45 * D, np.nan) for f in F if f.year >= 2016]
                if np.isfinite(v).sum() >= 5 and i in SIXK:
                    cur.append({"품목": SIXK[i], "명절": fn, "명절까지": r, "45일 앞 대비(%)": np.expm1(np.nanmean(v)) * 100, "아래": np.expm1(np.nanquantile(v, 0.25)) * 100, "위": np.expm1(np.nanquantile(v, 0.75)) * 100})
    d = pd.DataFrame(rows)
    d["both"] = (d.cal + d.hol) / 2
    pd.DataFrame(cur).to_csv(OUT / "holiday15_curve.csv", index=False)
    out = []
    for per, lo, hi in (("개발 2016~2021", 2016, 2021), ("평가 2022~2026", 2022, 2026)):
        v = d[d.해.between(lo, hi)]
        for grp, q0 in {"63개 가격": v, "여섯 품목": v[v["item"].isin(SIXK)], **{n: v[v["item"] == k] for k, n in SIXK.items()}}.items():
            for fn in ("설", "추석"):
                q = q0[q0.명절 == fn]
                for k in (7, 14, 30):
                    z = q[q.k == k]
                    if len(z) < 20:
                        continue
                    j = judge(z.hol, z.cal, z.y, z.goal)
                    out.append({"기간": per, "대상": grp, "명절": fn, "며칠 뒤": k, "n": len(z), "명절 수": z.goal.nunique(), "그대로": ape(z.now, z.y).mean(), "달력 계절": j["ref"], "명절 날수 계절": j["cand"], "반반": ape(z.both, z.y).mean(), "준 몫(%)": j["gain_pct"], "p": j["p"], "ci_high": j["ci_high"]})
                    log("H5 명절", f"{grp} {fn} {k}일", per, "MAPE", j["cand"])
    r = pd.DataFrame(out)
    m = (r.기간.str.startswith("평가")) & (r.대상 == "63개 가격")
    r.loc[m, "p_holm"] = holm(r.p[m])
    r.to_csv(OUT / "holiday15.csv", index=False)
    print(r[r.대상.isin(["63개 가격", "여섯 품목"]) | (r["며칠 뒤"] == 14)].round(2).to_string())


def recover() -> None:
    """크게 움직인 뒤 되돌아오는 데 걸리는 달. 14차의 정의(한 달 15%, 절반 회복)를 문턱 10·15·20%, 회복 50·100%, 개발·평가, 해마다로 넓힌다."""
    f = pd.read_parquet(W / "r14/table14.parquet", columns=["country", "item", "t", "c4"])
    f = f[f.country == "KR"]
    L = pd.concat([pd.read_parquet(W / f"r14/long_{h}.parquet") for h in range(1, 7)]).merge(f, on=["country", "item", "t"])
    L = L[~L["item"].isin(["apple", "pear"])]
    C = {"해외 함께": "tree|함께", "한국만": "tree|한국만", "평년 계절": "계절"}
    A = {c: L.pivot_table(index=["item", "t"], columns="h", values=v) for c, v in {**C, "실제": "y"}.items()}
    ok = np.logical_and.reduce([a.reindex(A["실제"].index).notna().all(axis=1) for a in A.values()])
    c4 = L.drop_duplicates(["item", "t"]).set_index(["item", "t"]).c4.reindex(A["실제"].index)
    rows = []
    for th in (0.10, 0.15, 0.20):
        for fr in (0.5, 1.0):
            m = ok & (c4.abs() >= np.log(1 + th)).to_numpy()
            k, up = (-fr * c4[m]).to_numpy()[:, None], (c4[m] > 0).to_numpy()
            first = {}
            for c, a in A.items():
                x = a.reindex(A["실제"].index)[m].to_numpy()
                hit = np.where(up[:, None], x <= k, x >= k)
                first[c] = np.where(hit.any(1), hit.argmax(1) + 1, 7)
            d = pd.DataFrame(first, index=c4[m].index).reset_index()
            d["해"], d["달"] = d.t // 48, (d.t // 4).astype(str)
            med = int(d[d.해 < 2022].실제.median())
            d["늘 같은 값"] = med
            for per, q in {"개발 2016~2021": d[d.해.between(2016, 2021)], "평가 2022~2026": d[d.해 >= 2022], "평가, 여섯 품목": d[(d.해 >= 2022) & d["item"].isin(SIXK)], **{str(y): d[d.해 == y] for y in range(2016, 2027)}}.items():
                if len(q) < 15:
                    continue
                e = (q["해외 함께"] - q.실제).abs()
                r0 = (q["평년 계절"] - q.실제).abs()
                lo, hi, p = boot(q.달, e - r0, 4000)
                rows.append({"문턱(%)": th * 100, "회복 몫": fr, "기간": per, "n": len(q), "달": q.달.nunique(), "여섯 달 안 회복(%)": (q.실제 <= 6).mean() * 100, **{f"{c} 어긋남(달)": (q[c] - q.실제).abs().mean() for c in ("해외 함께", "한국만", "평년 계절", "늘 같은 값")}, "p": p})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "recover15.csv", index=False)
    print(r[~r.기간.str.isdigit()].round(3).to_string())
    print(r[r.기간.str.isdigit() & (r["문턱(%)"] == 15) & (r["회복 몫"] == 0.5)].round(2).to_string())


def turn() -> None:
    """고점·저점: 지금(한 달에 네 번 재는 값)이 앞 석 달 최고에서 3% 안이고, 앞으로 석 달 안에 10% 넘게 내리며 그 전에 3% 넘게 더 오르지 않으면 '고점 근처'. 저점은 거꾸로."""
    import lightgbm as lgb
    f = pd.read_parquet(W / "r14/table14.parquet")
    f = f[f.country == "KR"].sort_values(["item", "t"]).reset_index(drop=True)
    p = f.groupby("item").p
    fut = np.column_stack([p.shift(-k) for k in range(1, 13)]) - f.p.to_numpy()[:, None]
    past = np.column_stack([p.shift(k) for k in range(1, 13)]) - f.p.to_numpy()[:, None]
    ok = np.isfinite(fut).all(1) & np.isfinite(past).all(1)
    res = {}
    for n, s in (("고점", 1), ("저점", -1)):
        F, Q = s * fut, s * past
        cand = np.nanmax(np.where(np.isfinite(Q), Q, -9), 1) <= np.log(1.03)      # 지금이 앞 석 달의 끝값에 가까움(그날 알 수 있음)
        big = F <= np.log(0.9)
        first = np.where(big.any(1), big.argmax(1), 99)
        runup = np.array([row[: k + 1].max() if k < 99 else 9 for row, k in zip(F, first)])
        f[f"y{n}"], f[f"c{n}"] = np.where(ok, big.any(1) & (runup <= np.log(1.03)), np.nan), cand
        res[n] = 1
    cols = [c for c in f.columns if c[0] in "cm" and c[1:].isdigit()] + ["vol", "volr", "range", "norm", "U1", "U2", "U3", "S3", "L3"]
    f["mon"], f["yr"] = f.t % 48 // 4 + 1, f.t // 48
    X = f[cols + ["mon"]]
    out, pr = [], []
    for n in res:
        f["prob"] = np.nan
        for y in range(2016, 2027):
            a = (f.t + 13 < y * 48) & f[f"y{n}"].notna() & f[f"c{n}"]
            z = (f.yr == y) & f[f"c{n}"]
            m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.04, num_leaves=15, min_child_samples=60, colsample_bytree=0.6, subsample=0.7, subsample_freq=1, reg_lambda=10, verbose=-1, num_threads=1, random_state=15).fit(X[a], f.loc[a, f"y{n}"].astype(int))
            f.loc[z, "prob"] = m.predict_proba(X[z])[:, 1]
        s = 1 if n == "고점" else -1
        f["r계절"] = -s * f.U3.fillna(0)
        f["r평년보다 높이"] = s * f.norm.fillna(0)
        dv = f[f.yr.between(2016, 2021) & f.prob.notna() & f[f"y{n}"].notna()]
        th = {}
        for c in ("prob", "r계절", "r평년보다 높이"):
            g = np.quantile(dv[c], np.arange(0.5, 0.996, 0.01))
            pc = [(dv[c] >= t).pipe(lambda k: dv.loc[k, f"y{n}"].mean()) for t in g]
            hit = [t for t, q in zip(g, pc) if q >= 0.7]
            th[c] = hit[0] if hit else g[int(np.nanargmax(pc))]
        ev = f[(f.yr >= 2022) & f.prob.notna() & f[f"y{n}"].notna()]
        for grp, q in {"63개 가격": ev, **{ko: ev[ev["item"] == k] for k, ko in SIXK.items()}}.items():
            yv = q[f"y{n}"].astype(int)
            for c in th:
                r = q[c].rank()
                n1, n0 = yv.sum(), (1 - yv).sum()
                auc = (r[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
                al = q[c] >= th[c]
                out.append({"종류": n, "대상": grp, "방법": {"prob": "15차 모델", "r계절": "평년 석 달 움직임", "r평년보다 높이": "평년보다 높낮이"}[c], "후보 줄": len(q), "평소 비율(%)": yv.mean() * 100, "AUC": auc, "부른 줄": int(al.sum()), "정밀도(%)": yv[al].mean() * 100, "재현율(%)": al[yv == 1].mean() * 100})
        pr.append(ev[["item", "t", "prob", f"y{n}"]].rename(columns={f"y{n}": "y"}).assign(종류=n))
    r = pd.DataFrame(out)
    r.to_csv(OUT / "turn15.csv", index=False)
    pd.concat(pr).to_parquet(OUT / "turn15_pred.parquet")
    for x in r[r.대상 == "63개 가격"].itertuples():
        log("D 전환점", f"{x.종류} {x.방법}", "평가", "AUC", x.AUC)
    print(r.round(2).to_string())
    # 추세가 얼마나 이어지나: 지그재그 10% 기준의 오름·내림 길이
    dur = []
    for i, g in f.groupby("item"):
        x, t = g.p.to_numpy(), g.t.to_numpy()
        piv, d_, ext = 0, 0, 0
        for k in range(1, len(x)):
            if d_ >= 0 and x[k] > x[ext] or d_ <= 0 and x[k] < x[ext]:
                ext = k
                d_ = d_ or (1 if x[k] > x[piv] + np.log(1.1) else -1 if x[k] < x[piv] - np.log(1.1) else 0)
            elif d_ and abs(x[k] - x[ext]) >= np.log(1.1):
                dur.append({"item": i, "방향": "오름" if d_ > 0 else "내림", "달": (t[ext] - t[piv]) / 4, "크기(%)": np.expm1(abs(x[ext] - x[piv])) * 100, "해": t[ext] // 48})
                piv, ext, d_ = ext, k, -d_
    d = pd.DataFrame(dur)
    q = d.groupby([d["item"].map(SIXK).fillna("그 밖의 57개"), "방향"]).agg(횟수=("달", "size"), 보통_달=("달", "median"), 짧은_넷중하나=("달", lambda s: s.quantile(0.25)), 긴_넷중하나=("달", lambda s: s.quantile(0.75)), 보통_크기=("크기(%)", "median")).reset_index()
    q.to_csv(OUT / "turn15_dur.csv", index=False)
    print(q.round(1).to_string())


if __name__ == "__main__":
    {"holiday": holiday, "recover": recover, "turn": turn}[sys.argv[1]]()
