"""6절. 지금 살까, 기다릴까: 앞으로 몇 달 치를 미리 살지 정하는 가상 계산. -> purchase15.csv, purchase15_today.csv, purchase15_sens.csv, farm15.csv, parts15.csv

매월 23일에 앞 1~K달에 쓸 물량을 하나씩 본다. '지금 값 + 그달까지의 보관·감모·이자·품질 손실'이, 더 기다렸다 살 때 드는 값(예측) 가운데 가장 싼 것보다 문턱 넘게 싸면 지금 산다. 아니면 기다리고, 끝까지 안 샀으면 그달에 산다.
내는 값: 미리 살 때는 그날까지 7일의 평균 가격, 그달에 살 때는 그달의 실제 평균 가격. 견줌: 달마다 그달에 사기.
문턱은 2017~2021년에서 고르고(움직이지 않는 것도 고를 수 있음) 2022년 뒤로 채점한다. 도매가격으로 한 계산이며 실제 매장의 절감액이 아니다. 비용은 모두 가정이다.
"""

import sys

import numpy as np
import pandas as pd
from common15 import HEAD, KO, OUT, RAW, SIX, P, boot, holm, log
from price15 import now, truth

rng = np.random.default_rng(15)
# 품목별 가정: 최대 달수, 달마다 보관비(원/kg), 달마다 감모, 한 번의 품질 손실(얼려 둔 고기를 덜 쳐주는 몫)
A = {"onion": (3, 10, .015, 0), "clove": (6, 25, .010, 0), "apple": (3, 25, .015, 0), "pear": (3, 25, .020, 0), "beef": (6, 40, .003, .05), "pork": (6, 40, .003, .05)}
REP = {"apple": "apple_rep", "pear": "pear_rep"}
RATE, CUTS = 0.06 / 12, (0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 9.0)
DV = ("2017-01", "2021-12")


def carry(p, j, a, m=1.0):
    """지금 p원에 1kg을 사서 j달 뒤에 쓸 때의 전체 값(원/kg)."""
    K, keep, waste, q = a
    return p * (1 + m * (RATE * j + q)) / (1 - m * waste) ** j + m * keep * j


def run(px, tr, f, a, cut, m=1.0):
    """px: 기준 달 → 지금 값(원). tr: 달 → 실제 값(원). f: (기준 달, h) → 예측(원). 목표 달마다 낸 값."""
    K, pay, early = a[0], {}, {}
    for o in px.index:
        for j in range(1, K + 1):
            g = o + j
            if g in pay or g not in tr.index:
                continue
            c = carry(px[o], j, a, m)
            later = [carry(f.get((o, i), np.nan), j - i, a, m) for i in range(1, j)] + [f.get((o, j), np.nan)]
            if np.isfinite(later[-1]) and c < np.nanmin(later) * (1 - cut):
                pay[g], early[g] = c, j
    return pd.Series({g: pay.get(g, tr[g]) for g in tr.index}), pd.Series(early, dtype=float)


def ideal(px, tr, a, m=1.0):
    return pd.Series({g: min([tr[g]] + [carry(px[g - j], j, a, m) for j in range(1, a[0] + 1) if g - j in px.index]) for g in tr.index})


def fill(f, px, K):
    """1·2·3·6달 예측 사이(4·5달)는 곧은 선으로 잇는다."""
    out = {}
    for o, q in f.groupby("o"):
        q = q.dropna(subset=["v"]).sort_values("h")
        if len(q) and o in px.index:
            for h in range(1, K + 1):
                if h <= q.h.max():
                    out[(o, h)] = float(np.exp(np.interp(h, [0, *q.h], [np.log(px[o]), *q.v])))
    return out


def world(i):
    a = A[i]
    y = truth(i).dropna()
    n = now(REP.get(i, i))                                                           # 사과·배는 정답과 같은 줄(그달의 조사 품종)
    px = np.exp(n["last"] if "wk" not in n else n.wk).dropna()
    d = pd.read_parquet(OUT / "final15_pred.parquet")
    d = d[(d["item"] == i) & d.h.isin([1, 2, 3, 6])].copy()
    d["o"] = [P(g) - h for g, h in zip(d.goal, d.h)]
    F = {"15차 예측": fill(d.assign(v=d.R15)[["o", "h", "v"]], px, a[0]), "12차 예측": fill(d[d.h != 2].assign(v=d.r12)[["o", "h", "v"]], px, a[0])}
    sea, rev, tru = {}, {}, {}
    for o in px.index:
        past = y[y.index <= o - 1]
        for h in range(1, a[0] + 1):
            ch = [y[o + h - 12 * k] - y[o - 12 * k] for k in range(1, 6) if o + h - 12 * k in past.index and o - 12 * k in past.index]
            sea[(o, h)] = px[o] * np.exp(np.mean(ch)) if len(ch) >= 3 else np.nan
            rev[(o, h)] = float(np.exp(past.tail(12).mean())) if len(past) >= 12 else np.nan
            tru[(o, h)] = float(np.exp(y[o + h])) if o + h in y.index else np.nan
    return px, np.exp(y), {**F, "평년 계절": sea, "12달 평균으로 돌아간다고 보기": rev}, a


def assess(name, px, tr, F, a, m=1.0, dv=DV):
    rows, base = [], tr[HEAD[0] : HEAD[1]]
    for n, f in F.items():
        cut = min(CUTS, key=lambda c: run(px, tr[dv[0] : dv[1]], f, a, c, m)[0].mean())
        pay, early = run(px, base, f, a, cut, m)
        r = pd.DataFrame({"g": base.index, "s": (base - pay).to_numpy() / base.mean() * 100})
        bl = np.arange(len(r)) // 6
        lo, hi, p = boot(bl, r.s.to_numpy()) if (r.s != 0).any() else (0.0, 0.0, 1.0)
        rows.append({"품목": name, "방법": n, "고른 문턱(%)": "미리 사지 않음" if cut > 1 else f"{cut * 100:.0f}", "달 수": len(r), "미리 산 달": len(early), "절감(%)": r.s.mean(), "90% 아래": lo, "90% 위": hi, "p": p, "손해 본 달": int((r.s < -1e-9).sum()), "가장 나쁜 달(%)": float(((base - pay) / base).min() * 100)})
    z = (base - ideal(px, base, a, m))
    rows.append({"품목": name, "방법": "앞날을 다 알 때(상한)", "고른 문턱(%)": "", "달 수": len(base), "미리 산 달": int((z > 0).sum()), "절감(%)": z.mean() / base.mean() * 100, "손해 본 달": 0})
    return rows


def compare(W):
    """15차 예측이 계절·12차보다 정말 나은가(달마다의 절감을 짝지어 견줌, 여섯 달 덩어리). -> purchase15_pair.csv"""
    out = []
    for n, (px, tr, F, a) in W.items():
        base, s = tr[HEAD[0] : HEAD[1]], {}
        for m, f in F.items():
            cut = min(CUTS, key=lambda c: run(px, tr[DV[0] : DV[1]], f, a, c, 1.0)[0].mean())
            s[m] = (base - run(px, base, f, a, cut, 1.0)[0]).to_numpy() / base.mean() * 100
        for m in ("평년 계절", "12차 예측"):
            d = s["15차 예측"] - s[m]
            lo, hi, p = boot(np.arange(len(d)) // 6, d) if (d != 0).any() else (0.0, 0.0, 1.0)
            out.append({"품목": n, "견준 방법": m, "15차가 더 아낀 몫(%p)": d.mean(), "90% 아래": lo, "90% 위": hi, "p": p})
    pd.DataFrame(out).to_csv(OUT / "purchase15_pair.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string())


def parts():
    """돼지 부위 도매가(축산물품질평가원 월별)와 경락가의 움직임. 경락가 예측 → 부위 예측."""
    d = pd.read_csv(RAW / "ekape_part_price/pork_part_price_month.csv")
    d.index = pd.PeriodIndex(d.pop("month"), freq="M")
    x = np.log(d.astype(float))
    car = truth("pork")
    fz = pd.read_parquet(OUT / "final15_pred.parquet")
    fz = fz[(fz["item"] == "pork") & fz.h.isin([1, 2, 3, 6])].copy()
    fz["o"] = [P(g) - h for g, h in zip(fz.goal, fz.h)]
    fc = {(o, h): v for o, h, v in zip(fz.o, fz.h, fz.R15)}
    W, info = {}, []
    for c in ("삼겹살", "목심", "앞다리", "뒷다리", "등심"):
        rows, y = [], x[c].dropna()
        for o in pd.period_range("2020-06", "2026-11", freq="M"):
            for h in (1, 2, 3, 6):
                tr = [(car[g] - car[g - h], y[g] - y[g - h]) for g in y.index if g <= o - 1 and g - h in y.index]   # 기준 달의 부위 값은 아직 공개 전
                if len(tr) < 12 or o not in y.index or (o, h) not in fc:
                    continue
                u, v = np.array(tr).T
                b = (u @ v) / (u @ u + 0.01)
                if o - 1 not in y.index:
                    continue
                rows.append({"o": o, "h": h, "v": y[o - 1] + b * (fc[(o, h)] - car[o - 1]), "b": b, "y": y.get(o + h, np.nan), "last": y[o - 1], "ly": y.get(o + h - 12, np.nan)})   # 공개된 지난달 값에서 출발
        r = pd.DataFrame(rows)
        px = np.exp(y)
        F = {"15차 예측(경락가 → 부위)": fill(r[["o", "h", "v"]], px, 6)}
        se = {}
        for o in px.index:
            for h in range(1, 7):
                ch = [y[o + h - 12 * k] - y[o - 12 * k] for k in range(1, 6) if o - 12 * k in y.index and o + h - 12 * k in y.index and o + h - 12 * k <= o - 1]
                se[(o, h)] = px[o] * np.exp(np.mean(ch)) if ch else np.nan
        F["평년 계절"] = se
        W[c] = (px, np.exp(y), F, A["pork"])
        e = r[r.y.notna() & (r.o >= P("2022-01"))]
        for h in (1, 3, 6):
            q = e[e.h == h]
            info.append({"부위": c, "몇 달 뒤": h, "달 수": len(q), "15차 오차(%)": (np.exp(q.v - q.y) - 1).abs().mean() * 100, "공개된 마지막 값 그대로(%)": (np.exp(q["last"] - q.y) - 1).abs().mean() * 100, "작년 같은 달(%)": (np.exp(q.ly - q.y) - 1).abs().mean() * 100, "경락가 1% 움직일 때(%)": q.b.iloc[-1]})
    pd.DataFrame(info).to_csv(OUT / "parts15.csv", index=False)
    print(pd.DataFrame(info).round(2).to_string())
    return W


def farm():
    """양파 농가: 7월에 팔까, 넣어 두고 9월~이듬해 3월에 나눠 팔까. 6월 생산량 전망으로 본 그해 평균 가격이 7월 값과 비용을 넘으면 넣는다."""
    s = pd.read_csv(OUT / "season15_rows.csv")
    s = s[s["item"] == "onion"].set_index("연산")
    y, rows = np.exp(truth("onion")), []
    for yr, r in s.iterrows():
        j, held = P(f"{yr}-07"), [P(f"{yr}-09") + k for k in range(7)]
        if any(g not in y.index for g in [j, *held]) or not np.isfinite(r["관측 월보 전망"]):
            continue
        net = lambda p, k, m=1.0: p * (1 - m * .02) ** k * (1 - m * RATE * k) - m * (10 * k + 12)
        sell, store = y[j], np.mean([net(y[g], 2 + k) for k, g in enumerate(held)])
        see = {n: np.mean([net(np.exp(r[c]), 2 + k) for k in range(7)]) for n, c in (("6월 생산량 전망", "관측 월보 전망"), ("작년 평균", "작년"), ("평년 세 해", "평년 3해"), ("14차 장기", "14차 장기 모델"))}
        rows.append({"연산": yr, "7월에 팔기": sell, "넣어 두었다 팔기(비용 뺀 값)": store, **{n: store if v > sell else sell for n, v in see.items()}, "다 알 때": max(sell, store)})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "farm15.csv", index=False)
    print(d.round(0).to_string())
    print(d.drop(columns="연산").mean().round(0).to_string())


def today():
    """15차 원장의 마지막 기준 달로 본 '지금 살까'. 예측 범위 안에서 결론이 바뀌면 '확실하지 않음'으로 적는다."""
    from live15 import LIVE, read
    L = [r for r in read(LIVE / "forecasts.jsonl") if r["kind"] == "price" and not r["slot"].endswith("H4")]
    L = [r for r in L if r["forecast_id"] not in {x.get("corrects") for x in L}]        # 정정된 옛 줄은 쓰지 않는다
    o, pk = P(max(r["origin_month"] for r in L)), pd.read_csv(OUT / "purchase15.csv").set_index(["품목", "방법"])
    rows = []
    for i in SIX:
        a, n = A[i], now(REP.get(i, i))
        px = float(np.exp(n.wk[o]))
        f = {int(r["target_name"][1:]): r for r in L if r["series"] == i and r["origin_month"] == str(o)}
        cut = pk.loc[(KO[i], "15차 예측"), "고른 문턱(%)"]
        for h in (1, 2, 3, 6):
            if h > a[0]:
                continue
            c, v = carry(px, h, a), f[h]
            lo, hi = v["interval80"]
            say = "지금 사는 쪽" if c < lo else "기다리는 쪽" if c > hi else "확실하지 않음, 기운 쪽은 " + ("지금 사기" if c < v["prediction"] else "기다리기")
            rows.append({"품목": KO[i], "쓸 달": str(o + h), "지금 값(최근 7일)": round(px), "지금 사서 그때까지 두는 값": round(c), "예측": v["prediction"], "80% 아래": lo, "80% 위": hi, "차이(%)": (v["prediction"] / c - 1) * 100, "답": say, "과거 이 방법의 절감(%)": pk.loc[(KO[i], "15차 예측"), "절감(%)"], "고른 문턱": cut})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "purchase15_today.csv", index=False)
    print(d.round(1).to_string())


def main():
    rows, W = [], {KO[i]: world(i) for i in SIX}
    PT = parts()
    for n, w in W.items():
        rows += assess(n, *w)
    for n, w in PT.items():
        rows += assess(f"돼지 {n}", *w, dv=("2021-01", "2021-12"))
    d = pd.DataFrame(rows)
    k = d.p.notna()
    d.loc[k, "Holm p"] = holm(d.p[k].to_numpy())
    d.to_csv(OUT / "purchase15.csv", index=False)
    print(d.round(2).to_string())
    for r in d[d.방법.str.startswith("15차")].itertuples():
        log("구매 모의", r.품목, "평가", "절감(%)", r[6])
    s = []
    for m in (0.5, 1.0, 2.0):
        for n, w in {**W, **{f"돼지 {k}": v for k, v in PT.items()}}.items():
            for r in assess(n, *w, m=m, dv=DV if n in W else ("2021-01", "2021-12")):
                if r["방법"].startswith("15차") or "상한" in r["방법"]:
                    s.append({"비용 배수": m, **{k: r.get(k) for k in ("품목", "방법", "미리 산 달", "절감(%)")}})
    pd.DataFrame(s).to_csv(OUT / "purchase15_sens.csv", index=False)
    print(pd.DataFrame(s).pivot_table(index=["품목", "방법"], columns="비용 배수", values="절감(%)").round(2).to_string())
    farm()
    compare(W)


if __name__ == "__main__":
    today() if sys.argv[1:] == ["today"] else main()
