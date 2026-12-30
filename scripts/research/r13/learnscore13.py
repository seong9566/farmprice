"""자율 학습 실험실의 채점(H1~H4)과 학습 곡선, 망각, 적응 속도, 해로운 학습.

    python scripts/research/r13/learnscore13.py      # learn13.csv, learn13_year.csv, learn13_curve.csv, learn13_forget.csv, learn13_adapt.csv, memory13.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common13 import A, B, OUT, SIX, ape, holm, judge, log

H = {"d7": 7, "d30": 30}


def goal(d: pd.DataFrame, t: str) -> pd.Series:
    g = (d.date + pd.Timedelta(days=H[t])).dt.to_period("M") if t in H else d.date.dt.to_period("M") + int(t[1:])
    return g.astype(str)


def feedback(d: pd.DataFrame, col: str, half: float = 60, lam: float = 0.25) -> pd.Series:
    """줄마다 최근에 공개된 오차(로그)의 지수 평균(반감기 60일)의 1/4을 더한다. 하루 단위의 실패 되먹임."""
    out = d[col].copy()
    for _, g in d.groupby("key"):
        e, day, k = (g.y - g[col]).to_numpy(), g.date.to_numpy(), g.known.to_numpy()
        o, at, s, v, last, r = np.argsort(k, kind="stable"), 0, 0.0, 0.0, None, np.zeros(len(g))
        for i in range(len(g)):
            while at < len(g) and k[o[at]] < day[i]:
                j = o[at]
                if np.isfinite(e[j]):
                    q = 1.0 if last is None else 0.5 ** ((k[j] - last) / np.timedelta64(1, "D") / half)
                    s, v, last = s * q + e[j], v * q + 1, k[j]
                at += 1
            r[i] = lam * s / (v + 10)
        out.loc[g.index] = g[col] + r
    return out


def main() -> None:
    R, Y, C, F, M, AD = [], [], [], [], [], []
    for t in ("d7", "d30", "m1", "m3"):
        for kind in ("ridge", "tree"):
            f = OUT / f"learn_{kind}_{t}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            d["goal"] = goal(d, t)
            d["해마다 + 실패 되먹임"] = feedback(d, "해마다")
            if kind == "ridge":
                d["날마다 + 실패 되먹임"] = feedback(d, "날마다")
            d = d[d.y.notna()]
            pol = [c for c in d if any(k in c for k in ("마다", "최근", "반감기", "멈춤"))]
            for grp, m in {"63개 줄": np.ones(len(d), bool), "기존 6개": d.key.isin(SIX).to_numpy()}.items():
                for per, (a, b) in {"A": A, "B": B}.items():
                    q = d[m & d.goal.between(a, b)]
                    ref = "2017년 말에 멈춤" if per == "B" else "2015년 말에 멈춤"
                    for c in pol:
                        if per == "A" and any(y in c for y in ("2017년", "2019년", "2021년")):
                            continue
                        j = judge(q[c], q[ref], q.y, q.goal, {"m3": 6}.get(t, 1))
                        R.append({"model": kind, "target": t, "group": grp, "period": per, "policy": c, "frozen": ref, **j, "now": ape(q.base, q.y).mean()})
                    if per == "B":
                        for y, g in q.groupby(q.goal.str[:4]):
                            Y += [{"model": kind, "target": t, "group": grp, "year": y, "policy": c, "mape": ape(g[c], g.y).mean()} for c in pol]
                        for yy in (2013, 2015, 2017, 2019, 2021):                       # 경험의 길이(2011년부터)
                            C.append({"model": kind, "target": t, "group": grp, "experience_years": yy - 2010, "mape": ape(q[f"{yy}년 말에 멈춤"], q.y).mean(), "learning_mape": ape(q["해마다"], q.y).mean(), "now": ape(q.base, q.y).mean()})
            if kind == "ridge":
                # 망각: 최근 것만 기억하는 모델이, 오래전(5년 넘게 지난) 비슷한 거친 장면에서 전체를 기억하는 모델보다 얼마나 나쁜가
                q = d[d.goal.between(*B)].copy()
                q["big"] = q.y.abs() > 2.5 * q.scale
                for c in ("최근 2년", "최근 3년", "최근 5년", "반감기 1년", "반감기 2년", "반감기 4년"):
                    for nm, g in {"평소": q[~q.big], "크게 움직인 때": q[q.big]}.items():
                        F.append({"target": t, "policy": c, "situation": nm, "n": len(g), "recent_only": ape(g[c], g.y).mean(), "all_memory": ape(g["달마다"], g.y).mean()})
                # 적응: 품목의 평균 움직임이 바뀐 뒤(사후 구조 변화 표) 몇 주 동안 멈춘 모델과 배우는 모델의 차이
                br = pd.read_csv(OUT / "regime13_break.csv", parse_dates=["break"]).dropna(subset=["break"])
                for r in br.itertuples():
                    g = d[(d.key == r.item) & (d.date >= r[2]) & (d.date < r[2] + pd.Timedelta(days=360))]
                    for lo in range(0, 360, 60):
                        z = g[((g.date - r[2]).dt.days >= lo) & ((g.date - r[2]).dt.days < lo + 60)]
                        if len(z) >= 15:
                            AD.append({"target": t, "item": r.item, "break": r[2].date(), "days_after": lo, "year_refresh": ape(z["해마다"], z.y).mean(), "daily_refresh": ape(z["날마다"], z.y).mean(), "recent": ape(z["반감기 2년, 날마다"], z.y).mean(), "now": ape(z.base, z.y).mean()})
        f = OUT / f"memory_{t}.parquet"
        if f.exists():
            z = pd.read_parquet(f)
            z = pd.concat([z, *(pd.read_parquet(x) for x in [OUT / f"memory_{t}_rep.parquet"] if x.exists())])
            for kind in ("ridge", "tree"):
                l = pd.read_parquet(OUT / f"learn_{kind}_{t}.parquet", columns=["key", "date", "해마다"])
                q = z.merge(l, on=["key", "date"])
                q = q[q.y.notna()]
                q["goal"] = goal(q, t)
                for nm in ("own", "cat", "dtw"):
                    p = 0.65 * q["해마다"] + 0.35 * q[nm].fillna(q["해마다"])
                    for per, (a, b) in {"A": A, "B": B}.items():
                        for key, g in [("6개 묶음", q[q.key.isin(SIX)]), *q.groupby("key")]:
                            i = g.goal.between(a, b)
                            M.append({"target": t, "model": kind, "memory": nm, "period": per, "key": key, "memory_only": ape(g[nm][i].fillna(g.now[i] * 0), g.y[i]).mean(), **judge(p.loc[g.index][i] if g.index.is_unique else p[g.index][i], g["해마다"][i], g.y[i], g.goal[i])})
    M = pd.DataFrame(M)
    mi = (M.period == "B") & (M.key == "6개 묶음")
    M["p_holm"] = np.nan
    M.loc[mi, "p_holm"] = holm(M.p[mi])
    r = pd.DataFrame(R)
    main_ = (r.period == "B") & r.target.isin(["d7", "d30", "m1"]) & (r.group == "63개 줄") & (r.policy == "해마다") | (r.period == "B") & (r.target == "m1") & (r.group == "기존 6개") & (r.policy == "해마다")
    r["p_holm"] = np.nan
    r.loc[main_, "p_holm"] = holm(r.p[main_])
    r.to_csv(OUT / "learn13.csv", index=False)
    for n, x in {"learn13_year": Y, "learn13_curve": C, "learn13_forget": F, "learn13_adapt": AD, "memory13": M}.items():
        pd.DataFrame(x).to_csv(OUT / f"{n}.csv", index=False)
    print(r[main_][["model", "target", "group", "cand", "ref", "gain_pct", "ci_low", "ci_high", "p", "p_holm", "years_won", "raw_decision"]].round(3).to_string())
    print(pd.DataFrame(C).pivot_table(index=["model", "target", "group"], columns="experience_years", values="mape").round(2).to_string())
    print(r[(r.period == "B") & r.policy.str.contains("되먹임|^해마다$|^날마다$")].pivot_table(index=["model", "target", "group"], columns="policy", values="cand").round(3).to_string())
    x = pd.DataFrame(F); print(x.round(2).to_string())
    x = pd.DataFrame(AD); print(x[x.target == "d30"].groupby("days_after")[["year_refresh", "daily_refresh", "recent", "now"]].mean().round(2).to_string())
    x = pd.DataFrame(M); print(x[(x.period == "B")][["target", "model", "memory", "key", "cand", "ref", "gain_pct", "p", "years_won", "raw_decision"]].round(3).to_string())


if __name__ == "__main__":
    main()
