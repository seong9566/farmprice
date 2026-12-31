"""H6의 되짚기. 80/80을 넘은 칸이 진짜 쓸모인지 넷으로 본다. -> alarmcheck15.csv

1. 늘 울리기: 확률을 보지 않고 쉴 때마다 울려도 얼마나 맞나(긴 기간에서는 아무 때나 맞기 쉽다).
2. 오늘 가격 기준: 7일 평균은 이미 오른 가격을 늦게 따라가므로, '오늘 값과 7일 평균 가운데 높은(내림은 낮은) 쪽'에서 문턱을 넘어야 맞은 것으로 다시 센다.
3. 여섯 품목만.
4. 반년 묶음 부트스트랩으로 본 정밀도의 95% 범위와, 서로 다른 (품목, 반년) 수.
"""
import numpy as np
import pandas as pd
from alarm15 import HS, SIXK, TH, one, series
from common15 import OUT

r = pd.read_csv(OUT / "alarm15.csv")
r = r[r.규칙 == "15차 모델"].set_index(["며칠 안", "문턱(%)", "방향", "가격"])
S = {i: (s, s.rolling(7, min_periods=5).mean()) for i, s in series().items()}
rng, out = np.random.default_rng(15), []
for h in HS:
    for kd, kind in (("day", "하루"), ("hold", "7일 평균·지속")):
        g = pd.read_parquet(OUT / f"alarm_{h}_{kd}.parquet").sort_values(["item", "date"])
        g = g[g.date >= "2022-01-01"].reset_index(drop=True)
        g["code"], g["day"] = g["item"].astype("category").cat.codes.astype(np.int64), (g.date - pd.Timestamp("2010-01-01")).dt.days
        for sg in (1, -1):                                                       # 오늘 값과 7일 평균 가운데 불리한 쪽에서 본 앞 h일 7일 평균의 가장 큰 움직임
            q = np.full(len(g), np.nan)
            for i, z in g.groupby("item").groups.items():
                s, w = S[i]
                fw = (sg * w)[::-1].rolling(h, min_periods=max(3, h // 3)).max()[::-1].shift(-1)
                base = np.maximum(sg * s, sg * w)
                q[z] = (fw - base).reindex(g.date[z]).to_numpy()
            g["up" if sg > 0 else "dn"] = q
        for th in TH:
            for nm, sg, ko in (("u", 1, "오름"), ("d", -1, "내림")):
                k, m = f"{nm}{int(th * 100)}", r.loc[(h, int(th * 100), ko, kind)]
                A, Rz = map(np.array, one(g, g[f"p{k}"].to_numpy(), nm, th, h, m.컷))
                A0, R0 = map(np.array, one(g, np.ones(len(g)), nm, th, h, 0.5))
                if len(A) < 10:
                    continue
                a = g.iloc[A]
                ok, st = Rz > 0, (a["up" if sg > 0 else "dn"] > abs(np.log(1 + sg * th))).to_numpy()
                half = a.date.dt.year * 2 + (a.date.dt.month > 6)
                t = pd.DataFrame({"b": half.to_numpy(), "ok": ok}).groupby("b").ok.agg(["sum", "size"]).to_numpy()
                ix = rng.integers(0, len(t), (2000, len(t)))
                lo, hi = np.percentile(t[ix, 0].sum(1) / t[ix, 1].sum(1) * 100, [2.5, 97.5])
                six = a["item"].isin(SIXK).to_numpy()
                sa0 = g.iloc[A0]
                st0 = (sa0["up" if sg > 0 else "dn"] > abs(np.log(1 + sg * th))).to_numpy()
                out.append({"며칠 안": h, "문턱(%)": int(th * 100), "방향": ko, "가격": kind, "경보": len(A), "정밀도": ok.mean() * 100, "95% 아래": lo, "95% 위": hi, "재현율": m.재현율, "늘 울리면": (R0 > 0).mean() * 100, "오늘 값 기준 정밀도": st.mean() * 100, "오늘 값 기준 늘 울리면": st0.mean() * 100, "여섯 품목 경보": six.sum(), "여섯 품목 정밀도": ok[six].mean() * 100 if six.any() else np.nan, "묶음 수": len(set(zip(a["item"], half)))})
d = pd.DataFrame(out)
d.to_csv(OUT / "alarmcheck15.csv", index=False)
print(d[(d.가격 != "하루") | (d.h if "h" in d else d["며칠 안"] >= 30)].round(1).to_string())
w = d[(d.정밀도 >= 80) & (d.재현율 >= 80)]
print("80/80", len(w), "| 오늘 값 기준으로도", (w["오늘 값 기준 정밀도"] >= 80).sum(), "| 95% 아래가 80 이상", (w["95% 아래"] >= 80).sum())
