"""공급 정보의 값. 가격 식(14차 나무, 국내 셋 = 가격의 과거만)의 남은 오차를 '물량'으로 얼마나 줄일 수 있나. -> value15.csv, value15_item.csv, value15_pred.parquet

예측: 그날 낸 물량 전망(crop15, herd15)을 씀. 실제: 나중에 나온 물량을 안다고 침(실전 불가, 정보의 값).
물량 칸 둘: 목표 달 물량의 전년비, 그리고 그 전년비가 지금(최근 석 달) 전년비에서 얼마나 바뀌나. 기울기는 앞 해들로만, 품목 기울기는 전체 기울기 쪽으로 줄여 맞춘다.
"""

import sys

import numpy as np
import pandas as pd
from common15 import HEAD, OUT, P, W, ape, holm, judge, state, without_top2

SER = {"apple": "apple_rep", "pear": "pear_rep"}
GR = {"양파": ["onion"], "깐마늘": ["clove"], "사과": ["apple"], "배": ["pear"], "한우": ["beef"], "돼지": ["pork"], "과채류": ["aehobak", "cucumber_chwi", "cucumber_dadagi", "tomato", "cherry", "pepper_cheongyang", "pepper_green", "pepper_oimat", "eggplant", "paprika", "strawberry", "watermelon", "chamoe"], "엽근채소": ["baechu", "radish", "daepa", "jjokpa", "spinach", "lettuce_red", "yangbaechu", "carrot", "potato", "sweetpotato"], "과일": ["apple", "pear", "grape", "peach", "citrus", "persimmon"]}


def supply() -> pd.DataFrame:
    c = pd.read_parquet(OUT / "crop15_pred.parquet")[["item", "h", "g", "y", "m", "naive_cal", "yo3"]]
    h = pd.read_parquet(OUT / "herd15_pred.parquet")
    h["naive_cal"] = h.naive_cal
    h = h[["item", "h", "g", "y", "m", "naive_cal", "yo3"]]
    s = pd.concat([c, h], ignore_index=True)
    for k, v in (("p", s.m), ("t", s.y)):
        s[f"{k}1"] = (v - s.naive_cal).clip(-0.6, 0.6)
        s[f"{k}2"] = (s[f"{k}1"] - s.yo3).clip(-0.6, 0.6)
    return s


def price(h: int) -> pd.DataFrame:
    d = pd.read_parquet(W / f"r14/tr_{h}.parquet")
    inv = {v: k for k, v in SER.items()}
    d = d[~d["item"].isin(SER)]
    return pd.DataFrame({"item": d["item"].replace(inv).astype(str), "g": d.goal, "o": pd.PeriodIndex(d.goal, freq="M") - h, "now": d.now, "actual": d.actual, "b": d["P|tree|한국만 셋"]})


def main() -> None:
    S, rows, items, keep = supply(), [], [], []
    for h in (1, 3, 6):
        d = price(h).merge(S[S.h == h].drop(columns=["h", "y"]), on=["item", "g"], how="inner")
        d = d[d.actual.notna() & d.b.notna()].reset_index(drop=True)
        d["yr"] = d.g.str[:4].astype(int)
        gi = pd.PeriodIndex(d.g, freq="M")
        e = (d.actual - d.b).clip(-0.5, 0.5)
        for k in ("p", "t"):
            out = d.b.copy()
            X = d[[f"{k}1", f"{k}2"]].fillna(0).to_numpy()
            for y in range(2021, 2027):
                a = (gi < P(f"{y - 1}-12")) & d[f"{k}1"].notna()              # 그해 첫 기준일에 정답과 물량이 나와 있는 줄
                z = d.yr == y
                if a.sum() < 60:
                    continue
                A, r = X[a], e[a].to_numpy()
                g = np.linalg.solve(A.T @ A + 0.5 * np.eye(2), A.T @ r)
                for i in d["item"][z].unique():
                    q = (d["item"] == i).to_numpy()
                    u, w = X[a & q], e[a & q].to_numpy() - X[a & q] @ g
                    b = np.linalg.solve(u.T @ u + 1.0 * np.eye(2), u.T @ w) if len(u) else 0
                    out[z & q] = d.b[z & q] + X[z & q] @ (g + b)
            d[{"p": "pred", "t": "true"}[k]] = out
        v = d[d.g.between(*HEAD)]
        keep.append(v.assign(h=h))
        for n, L in {"33개 가격": sorted(v["item"].unique()), **GR}.items():
            q = v[v["item"].isin(L)]
            if q.empty:
                continue
            for c in ("pred", "true"):
                j = judge(q[c], q.b, q.actual, q.g, 6 if h >= 3 else 1)
                corr = np.corrcoef((q.actual - q.b).clip(-0.5, 0.5), q[f"{c[0]}2"].fillna(0))[0, 1]
                rows.append({"묶음": n, "h": h, "물량": {"pred": "예측한 물량", "true": "실제 물량(정보의 값)"}[c], **j, "drop2": without_top2(q[c], q.b, q.actual, q.g), "남은 오차와 물량의 상관": corr})
    r = pd.DataFrame(rows)
    m = r.물량 == "예측한 물량"
    r.loc[m, "p_holm"] = holm(r.p[m])
    r["state"] = [state(x, x["p_holm"], x["drop2"]) if x["물량"] == "예측한 물량" else "참고" for x in r.to_dict("records")]
    r.to_csv(OUT / "value15.csv", index=False)
    K = pd.concat(keep)
    K.drop(columns="o").to_parquet(OUT / "value15_pred.parquet")
    print(r[["묶음", "h", "물량", "n", "ref", "cand", "gain_pct", "p", "p_holm", "drop2", "남은 오차와 물량의 상관", "state"]].round(2).to_string())
    t = K.groupby(["item", "h"]).apply(lambda q: pd.Series({"base": ape(q.b, q.actual).mean(), "pred": ape(q.pred, q.actual).mean(), "true": ape(q["true"], q.actual).mean()}), include_groups=False)
    t["예측 이득(%)"], t["실제 이득(%)"] = (1 - t.pred / t.base) * 100, (1 - t["true"] / t.base) * 100
    t.reset_index().to_csv(OUT / "value15_item.csv", index=False)
    print(t["실제 이득(%)"].unstack().round(1).sort_values(1, ascending=False).to_string())


def why() -> None:
    """예측한 물량이 왜 가격에 도움이 안 되나: 작년과 달라진 폭 가운데 맞힌 몫, 못 맞힌 몫과 가격의 남은 오차의 상관. -> valuewhy15.csv"""
    v = pd.read_parquet(OUT / "value15_pred.parquet").dropna(subset=["p1", "t1", "actual", "b"])
    v["못 맞힌 물량"], v["가격 남은 오차"] = v.t1 - v.p1, v.actual - v.b
    out = [{"몇 달 뒤": h, "맞힌 몫(%)": (1 - (q["못 맞힌 물량"] ** 2).sum() / (q.t1**2).sum()) * 100, "못 맞힌 물량과 가격 오차의 상관": np.nanmean([z["못 맞힌 물량"].corr(z["가격 남은 오차"]) for _, z in q.groupby("item")])} for h, q in v.groupby("h")]
    pd.DataFrame(out).to_csv(OUT / "valuewhy15.csv", index=False)
    print(pd.DataFrame(out).round(2))


if __name__ == "__main__":
    why() if sys.argv[1:] == ["why"] else main()
