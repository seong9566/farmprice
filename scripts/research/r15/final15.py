"""15차 최종 조합과 목표 달성 현황. -> final15.csv, final15_pred.parquet, goals15.csv, history15.csv

계획의 규칙대로 개발 기간에서 고른 후보만 바꾸고(frozen15.json의 price.pick, anchor15의 고른 것), 나머지는 14차 값을 그대로 둔다.
"""

import json

import numpy as np
import pandas as pd
from common15 import (
    HEAD,
    HERE,
    KO,
    OUT,
    SIX,
    W,
    ape,
    holm,
    judge,
    log,
    state,
    without_top2,
)
from price15 import now as nowf
from price15 import refs, truth

HP = (1, 2, 3, 6, 9, 12)


def build() -> pd.DataFrame:
    fz, rows = json.loads((HERE / "frozen15.json").read_text()), []
    pr = pd.read_parquet(OUT / "price15_pred.parquet")
    an = pd.read_parquet(OUT / "anchor15_pred.parquet")
    a15 = pd.read_csv(OUT / "anchor15.csv")
    apick = a15[a15["고른 것"] & (a15.기간 == "평가")].set_index("h").무게.to_dict()
    for i in SIX:
        rp = {"apple": "apple_rep", "pear": "pear_rep"}.get(i, i)
        d = refs(i)
        for h in (2, 9, 12):                                                      # 장기 모델 표의 사과·배는 대표 줄 이름이 다르다
            if not (d.h == h).any():
                L = pd.read_parquet(W / f"r14/long_{h}.parquet")
                L = L[L["item"].astype(str) == rp]
                v = L.p.to_numpy() + L["tree|함께"].to_numpy()
                d = pd.concat([d, pd.DataFrame({"h": h, "g": pd.PeriodIndex.from_ordinals(L.t.to_numpy() // 4 - 1970 * 12, freq="M") + h, "r12": v, "r14": v, "T14": v})])
        else_ = d.h.isin([2, 9, 12])
        d.loc[else_, "r14"] = d.T14[else_]                                        # 14차가 실전 원장에 적은 장기 값은 '해외 함께'
        d["y"], d["goal"], d["item"] = truth(i).reindex(d.g).to_numpy(), d.g.astype(str), i
        r13 = pd.concat([pd.read_parquet(W / f"r14/final14_{n}.parquet").pipe(lambda x: x[x["item"].astype(str) == i]).assign(h=h)[["h", "goal", "r13", "now"]] for h, n in ((1, "NM"), (3, "M3"), (6, "M6"))])
        d = d.merge(r13.astype({"goal": str}), on=["h", "goal"], how="left", validate="one_to_one")
        n = nowf(i).last if i in ("pork", "beef", "onion", "clove") else None
        d["R15"], d["고른 것"] = d.r14, "14차 그대로"
        if i in ("pork", "beef"):
            q = pr[pr["item"] == i].set_index(["h", "goal"])
            for h in HP:
                c = fz["price"]["pick"][f"{i}|{h}"]
                if c != "r12":
                    k = d.h == h
                    v = [q[c].get((h, g), np.nan) for g in d.goal[k]]
                    d.loc[k, "R15"], d.loc[k, "고른 것"] = v, {"없음": "15차 가격 식", "없음+12차": "15차 가격 식+12차", "달력": "15차 가격 식(달력)", "예측 물량": "15차 가격 식(예측 물량)"}[c]
        if i == "onion":
            q = an.set_index(["h", "goal"])
            for h, c in apick.items():
                k = d.h == h
                d.loc[k, "R15"], d.loc[k, "고른 것"] = [q[c].get((h, g), np.nan) for g in d.goal[k]], f"생산량 닻 {c[1:]}"
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    # 80% 범위: 기준일 전에 정답이 나온 지난 60달의 오차 크기 분위(보정된 순서 통계)
    d["w80"] = np.nan
    for (i, h), q in d.groupby(["item", "h"]):
        q = q.sort_values("g")
        e = (q.R15 - q.y).abs().to_numpy()
        for k, (ix, r) in enumerate(q.iterrows()):
            a = e[(q.g < r.g - h).to_numpy()]
            a = a[np.isfinite(a)][-60:]
            if len(a) >= 24:
                d.loc[ix, "w80"] = np.sort(a)[min(len(a) - 1, int(np.ceil(0.8 * (len(a) + 1))) - 1)]
    d["lo80"], d["hi80"] = d.R15 - d.w80, d.R15 + d.w80
    return d.drop(columns="g")


def main() -> None:
    d = build()
    d.to_parquet(OUT / "final15_pred.parquet")
    v = d[d.goal.between(*HEAD) & d.y.notna()]
    rows = []
    for (h, i), q in v.groupby(["h", "item"], sort=False):
        q = q.dropna(subset=["r12", "r14", "R15"])
        j = judge(q.R15, q.r14, q.y, q.goal, 6 if h >= 3 else 1)
        k = q.now.notna()
        rows.append({"h": h, "item": i, "품목": KO[i], "n": len(q), "12차": ape(q.r12, q.y).mean() if h in (1, 3, 6) else np.nan, "13차": ape(q.r13, q.y).mean() if h in (1, 3, 6) else np.nan, "14차": j["ref"], "15차": j["cand"], "14차 대비(%)": j["gain_pct"], "p": j["p"], "ci_high": j["ci_high"], "gain_pct": j["gain_pct"], "raw_decision": j["raw_decision"], "drop2": without_top2(q.R15, q.r14, q.y, q.goal), "고른 것": q["고른 것"].iloc[0], "80% 포함률": ((q.y >= q.lo80) & (q.y <= q.hi80)).mean() * 100, "최악 10%(14차)": np.sort(ape(q.r14, q.y))[-max(1, len(q) // 10) :].mean(), "최악 10%(15차)": np.sort(ape(q.R15, q.y))[-max(1, len(q) // 10) :].mean(), "방향(15차)": (np.sign(q.R15 - q.now) == np.sign(q.y - q.now))[k].mean() * 100 if k.any() else np.nan})
        log("최종 조합", f"{i} h{h}", "평가", "MAPE", j["cand"])
    r = pd.DataFrame(rows).sort_values(["h", "item"], key=lambda s: s.map({k: n for n, k in enumerate(SIX)}) if s.name == "item" else s)
    m = r["고른 것"] != "14차 그대로"
    r.loc[m, "p_holm"] = holm(r.p[m])
    r["판정"] = [state(x, x["p_holm"], x["drop2"]) if x["고른 것"] != "14차 그대로" else "바꾸지 않음" for x in r.to_dict("records")]
    r.drop(columns=["gain_pct", "raw_decision", "ci_high"]).to_csv(OUT / "final15.csv", index=False)
    print(r[["h", "품목", "n", "12차", "13차", "14차", "15차", "14차 대비(%)", "p", "p_holm", "drop2", "고른 것", "80% 포함률", "방향(15차)", "판정"]].round(2).to_string())
    # 목표
    g = pd.read_csv(W / "r14/goals14.csv").rename(columns={"R14": "14차"})
    nm = r[r.h == 1].set_index("품목")["15차"]
    new = {"양파 다음 달": 6.0, "통마늘 다음 달": 3.5, "깐마늘 다음 달": 1.7, "사과 다음 달": 6.5, "배 다음 달": 6.5, "한우 다음 달": 2.3, "돼지 다음 달": 3.5}
    g["15차"] = [nm.get(x.removesuffix(" 다음 달"), y) if x.endswith("다음 달") else y for x, y in zip(g.항목, g["14차"])]
    g["비고"] = np.where(g["15차"] != g["14차"], "15차 가격 식(개발 기간의 규칙으로 고름)", "새 모델 없음, 14차까지의 방법 유지")
    out = g[["묶음", "항목", "R1~R13 최우수(운영 가능한 것)", "14차", "15차", "목표", "비고"]].rename(columns={"R1~R13 최우수(운영 가능한 것)": "1~13차 최우수"})
    assert all(np.isclose(out.set_index("항목").목표.get(k), v) for k, v in new.items())
    six = lambda h, c: r[r.h == h][c].mean()
    pe = lambda c: np.mean([np.sort(ape(*q[[c, "y"]].dropna().to_numpy().T))[-max(1, len(q) // 10) :].mean() for _, q in v[v.h == 1].groupby("item")])
    k = v[v.now.notna() & (v.h == 1)]
    dirn = lambda c: (np.sign(k[c] - k.now) == np.sign(k.y - k.now)).mean() * 100
    pk6 = r[(r.h == 6) & (r["item"] == "pork")].iloc[0]
    cov = v[v.h == 1]
    ex = [("여섯 품목 다음 달 평균", six(1, "14차"), six(1, "15차"), 4.5, "작을수록 좋음"), ("돼지 6개월 뒤", pk6["14차"], pk6["15차"], 5.0, "작을수록 좋음"), ("3개월 평균 10% 줄이기", six(3, "14차"), six(3, "15차"), 0.9 * six(3, "14차"), "여섯 품목 평균"), ("6개월 평균 15% 줄이기", six(6, "14차"), six(6, "15차"), 0.85 * six(6, "14차"), "여섯 품목 평균"), ("12개월 평균 15% 줄이기", six(12, "14차"), six(12, "15차"), 0.85 * six(12, "14차"), "여섯 품목 평균, 14차는 장기 모델"), ("가장 크게 틀린 10% 15% 줄이기", pe("r14"), pe("R15"), 0.85 * pe("r14"), "다음 달, 여섯 품목 평균")]
    ex = pd.DataFrame([{"묶음": "15차에 더한 목표", "항목": a, "14차": b, "15차": c, "목표": t, "비고": n} for a, b, c, t, n in ex])
    c80 = ((cov.y >= cov.lo80) & (cov.y <= cov.hi80))[cov.w80.notna()].mean() * 100
    ex2 = pd.DataFrame([{"묶음": "15차에 더한 목표", "항목": "80% 범위에 실제가 든 비율(다음 달)", "15차": c80, "목표": 80, "비고": "75~85%면 달성"}, {"묶음": "15차에 더한 목표", "항목": "오르내림 방향 맞힘(다음 달)", "14차": dirn("r14"), "15차": dirn("R15"), "목표": 70, "비고": "클수록 좋음, 기준일의 마지막 가격 대비"}])
    out["도달"], ex["도달"], ex2["도달"] = out["15차"] <= out.목표, ex["15차"] <= ex.목표, [75 <= c80 <= 85, dirn("R15") >= 70]
    z = pd.concat([out, ex, ex2], ignore_index=True)
    z.to_csv(OUT / "goals15.csv", index=False)
    print(z.round(2).to_string(), "\n기존 34개 도달", int(out.도달.sum()), "더한 목표 도달", int(ex.도달.sum() + ex2.도달.sum()))
    q = v[v.w80.notna()]
    print(q.groupby("h").apply(lambda s: pd.Series({"포함률": ((s.y >= s.lo80) & (s.y <= s.hi80)).mean() * 100, "n": len(s)}), include_groups=False).round(1).T)


if __name__ == "__main__":
    main()
