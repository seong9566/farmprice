"""경제성(부11). 모두 가상 실험이다: 실제 거래 자료가 없어 도매가와 가정한 비용으로 셈한다. -> biz14.csv, biz14_acts.csv

농가 저장 판매, 저장업체 매매, 소·돼지 출하 미루기, 정육점 석 달 고정가 계약. 예측은 그때까지의 자료로 배운 장기 모델(long14)과 14차 최종값만 쓴다.
비용 가정(값 대비, 한 달): 양파 3.0%, 마늘 2.2%, 사과·배 3.0%(보관료+감모+이자, 13차와 같음). 소 출하 한 달 미루기 1.6%, 돼지 6%(사료, 살찐 만큼의 값 뺀 뒤).
"""

import numpy as np
import pandas as pd
from common14 import KO, OUT, boot, holm

KEEP = {"onion": 0.030, "clove": 0.022, "bulb_daeseo": 0.022, "apple_rep": 0.030, "pear_rep": 0.030, "potato": 0.030, "sweetpotato": 0.030}
HARV = {"onion": 6, "clove": 7, "apple_rep": 11, "pear_rep": 10}
NAME = {"apple_rep": "사과", "pear_rep": "배", "potato": "감자", "sweetpotato": "고구마", **KO}


KEPT = {}


def add(rows, who, what, item, rule, gain, block, base="바로 팔기(또는 늘 하던 대로)"):
    g = pd.Series(np.asarray(gain, float))
    KEPT[(who, what, item, rule)] = (g, np.asarray(block))
    if len(g) < 4:
        return
    lo, hi, p = boot(block, g) if g.abs().sum() > 0 else (0, 0, 1)
    rows.append({"누가": who, "무엇": what, "품목": item, "규칙": rule, "견줌": base, "결정 수": len(g), "움직인 몫(%)": (g != 0).mean() * 100, "평균 이득(%)": g.mean(), "낮음": lo, "높음": hi, "p": p, "이긴 몫(움직인 것 중 %)": (g[g != 0] > 0).mean() * 100 if (g != 0).any() else np.nan, "가장 나빴던 때(%)": g.min()})


def main() -> None:
    L = pd.concat([pd.read_parquet(OUT / f"long_{h}.parquet") for h in range(1, 14)], ignore_index=True).dropna(subset=["tree|함께", "tree|한국만"]).reset_index(drop=True)
    L["m"], L["yr"] = L.t % 48 // 4 + 1, L.t // 48
    rows, acts = [], []
    # 1. 농가: 수확한 달에 바로 팔까, 몇 달 뒤에 팔까(최대 여덟 달). 달마다 한 번 정하고 바꾸지 않는다
    for it, hm in HARV.items():
        q = L[(L["item"] == it) & (L.m == hm) & (L.h <= 8) & L.y.notna()]
        full = q.groupby("yr").h.nunique()
        q = q[q.yr.isin(full.index[full == 8]) & (q.yr >= 2017)]
        c = KEEP[it] * q.h
        for nm, f in {"AI(해외 함께)": q["tree|함께"], "AI(한국만)": q["tree|한국만"], "평년 계절": q["계절"], "앞날을 안다면": q.y}.items():
            z = q.assign(g=np.expm1(q.y) - c, e=np.expm1(f) - c)
            b = z.loc[z.groupby("yr").e.idxmax()]
            gain = np.where(b.e > 0, b.g, 0) * 100
            add(rows, "농가", "저장했다 팔기(8달까지)", NAME[it], nm, gain, b.yr.astype(str))
            acts.append(pd.DataFrame({"누가": "농가", "품목": NAME[it], "규칙": nm, "해": b.yr.to_numpy(), "몇 달 뒤": np.where(b.e > 0, b.h, 0), "이득(%)": gain}))
        k = q.assign(g=(np.expm1(q.y) - c) * 100)
        add(rows, "농가", "저장했다 팔기(8달까지)", NAME[it], "늘 석 달 뒤", k[k.h == 3].g, k[k.h == 3].yr.astype(str))
    # 2. 저장업체: 달마다 사서 1~3달 뒤 팔기. 비용보다 더 오를 것 같을 때만 산다
    q = L[L["item"].isin(KEEP) & L.h.isin([1, 2, 3]) & L.y.notna() & (L.yr >= 2017)].copy()
    q["c"] = q["item"].map(KEEP) * q.h + 0.02                                 # 사고파는 비용 2%
    for nm, col in {"AI(해외 함께)": "tree|함께", "평년 계절": "계절", "앞날을 안다면": "y", "늘 사기": None}.items():
        e = (np.expm1(q[col]) if col else 9) - q.c
        z = q.assign(e=e, g=(np.expm1(q.y) - q.c) * 100)
        b = z.loc[z.groupby(["item", "t"]).e.idxmax()] if col else z[z.h == 3]
        g = np.where(b.e > 0, b.g, 0)
        add(rows, "저장업체", "사서 1~3달 뒤 팔기", "저장 품목 7가지", nm, g, b.goal if "goal" in b else (b.yr * 12 + b.m).astype(str), "사지 않기")
        for i, w in b.assign(g=g).groupby("item"):
            add(rows, "저장업체", "사서 1~3달 뒤 팔기", NAME.get(i, i), nm, w.g, (w.yr * 12 + w.m).astype(str), "사지 않기")
    # 3. 출하를 한 달 미루기
    d = pd.read_parquet(OUT / "final14_D30.parquet")
    d = d[d.goal.between("2022-01", "2026-11") & d.actual.notna() & d["item"].isin(["beef", "pork"])].copy()
    d["w"] = pd.to_datetime(d.date).dt.to_period("W")
    d = d.drop_duplicates(["item", "w"])
    for it, c in (("beef", 0.016), ("pork", 0.06)):
        g = d[d["item"] == it]
        act = (np.expm1(g.actual - g.now) - c) * 100
        for nm, f in {"14차 예측": g.r14, "앞날을 안다면": g.actual}.items():
            add(rows, "농가", "출하 한 달 미루기", KO[it], nm, np.where(np.expm1(f - g.now) > c, act, 0), g.goal)
        add(rows, "농가", "출하 한 달 미루기", KO[it], "늘 미루기", act, g.goal)
    # 4. 정육점: 앞으로 석 달을 지금 값으로 묶는 계약(계약 웃돈 1%) 대 달마다 시세대로
    for it in ("beef", "pork"):
        q = L[(L["item"] == it) & L.h.isin([1, 2, 3]) & L.y.notna() & (L.yr >= 2017)]
        z = q.groupby("t").agg(y=("y", lambda s: np.expm1(s).mean()), ai=("tree|함께", lambda s: np.expm1(s).mean()), sea=("계절", lambda s: np.expm1(s).mean()), n=("h", "size"), yr=("yr", "first"), m=("m", "first"))
        z = z[z.n == 3]
        save = (z.y - 0.01) / (1 + z.y) * 100                                 # 시세대로 냈을 값에 견준 절감
        for nm, f in {"AI(해외 함께)": z.ai, "평년 계절": z.sea, "앞날을 안다면": z.y}.items():
            add(rows, "정육점", "석 달 고정가 계약", KO[it], nm, np.where(f > 0.01, save, 0), ((z.yr * 12 + z.m) // 6).astype(str), "달마다 시세대로")
        add(rows, "정육점", "석 달 고정가 계약", KO[it], "늘 계약", save, ((z.yr * 12 + z.m) // 6).astype(str), "달마다 시세대로")
        sd = pd.DataFrame({"시세": z.y, "묶음": 0 * z.y})
        rows[-1]["매입값 흔들림 줄임(%)"] = sd.시세.std() * 100
    r = pd.DataFrame(rows)
    i = r.규칙.str.contains("AI|14차")
    r.loc[i, "p_holm"] = holm(r.p[i])
    r["판정"] = np.where(~i, "", np.where((r["낮음"] > 0) & (r.p_holm < 0.1), "가상 실험에서 이득 확인", np.where(r["평균 이득(%)"] > 0, "이득은 있으나 확인 안 됨", "이득 없음")))
    r.to_csv(OUT / "biz14.csv", index=False)
    pd.concat(acts).to_csv(OUT / "biz14_acts.csv", index=False)
    print(r.round(2).to_string())
    # AI가 단순 규칙(평년 계절, 늘 석 달 뒤, 늘 계약)보다 나은가: 같은 결정끼리 짝지은 차이
    v = []
    for (who, what, item, rule), (g, b) in KEPT.items():
        if rule not in ("AI(해외 함께)", "14차 예측"):
            continue
        for other in ("AI(한국만)", "평년 계절", "늘 석 달 뒤", "늘 계약", "늘 미루기"):
            z = KEPT.get((who, what, item, other))
            if z is None or len(z[0]) != len(g) or not (g - z[0]).abs().sum():
                continue
            lo, hi, p = boot(b, g - z[0])
            v.append({"누가": who, "무엇": what, "품목": item, "AI": g.mean(), "단순 규칙": other, "그 이득": z[0].mean(), "차이(%p)": (g - z[0]).mean(), "낮음": lo, "높음": hi, "p": p})
    v = pd.DataFrame(v)
    v["p_holm"] = holm(v.p)
    v.to_csv(OUT / "biz14_vs.csv", index=False)
    print(v.round(3).to_string())


if __name__ == "__main__":
    main()
