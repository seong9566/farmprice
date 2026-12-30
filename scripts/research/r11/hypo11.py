"""행동 가설 여섯 개의 정량 답(서술, 표본 전체. 예측 성적이 아니다). 관측한 행동과 가격만 쓰고, 심리는 이름만 빌린 해석이라고 표에 적는다.

    python scripts/research/r11/hypo11.py    # hypo11.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as S
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import behav11 as H
import data11 as D
import onionfc11 as F
import others11 as X

ROWS = []


def add(q, what, item, n, effect, unit, lo=np.nan, hi=np.nan, p=np.nan, note=""):
    ROWS.append({"question": q, "test": what, "item": item, "n": n, "effect": effect, "unit": unit, "ci90_low": lo, "ci90_high": hi, "p": p, "note": note})


def ols(y, x, lags=0):
    d = pd.concat([pd.Series(np.asarray(y, float), name="y"), pd.DataFrame({k: np.asarray(v, float) for k, v in x.items()})], axis=1).dropna()
    m = sm.OLS(d.y, sm.add_constant(d.drop(columns="y")))
    return (m.fit(cov_type="HAC", cov_kwds={"maxlags": lags}) if lags else m.fit(cov_type="HC1")), len(d)


def area():
    """1. 지난해 값 → 이듬해 면적·사육. 폭락한 해와 폭등한 해의 기울기를 따로."""
    for item, prod in (("onion", "onion"), ("garlic", "garlic")):
        k = D.production(prod)
        k = k.assign(y=k.PRD_DE.astype(str).str[:4].astype(int), v=pd.to_numeric(k.DT, errors="coerce"))
        a = k[k.ITM_NM.str.contains("면적")].groupby("y").v.max()
        f = D.W / f"raw/ppi/{item}.csv"
        if not f.exists():
            continue
        q = pd.read_csv(f)
        c = q.columns[-1] if "index" not in q else "index"
        p = pd.Series(np.log(q[c].to_numpy(float)), q.month.astype(str).str.replace("-", "").str[:4].astype(int)).groupby(level=0).mean()
        cpi = p - p.rolling(5).mean().shift(1)
        d = pd.DataFrame({"da": np.log(a).diff(), "p": cpi.shift(1)}).dropna()
        d = d[(d.index >= 1990)]
        r, n = ols(d.da, {"neg": d.p.clip(upper=0), "pos": d.p.clip(lower=0)})
        for s, w in (("neg", "지난해 값이 평년보다 10% 낮을 때 면적 변화"), ("pos", "지난해 값이 평년보다 10% 높을 때 면적 변화")):
            g = -10 if s == "neg" else 10
            b = sorted(np.array(r.conf_int(0.1).loc[s]) * g)
            add("1 폭락 뒤 면적", w, item, n, r.params[s] * g, "%", *b, r.pvalues[s], "연 자료 1990~. 값은 생산자물가, 평년은 앞 5년 평균")
        w = r.t_test("neg = pos")
        add("1 폭락 뒤 면적", "손실 쪽 기울기 - 이익 쪽 기울기(손실 회피면 양수)", item, n, float(w.effect[0]), "탄력성", p=float(w.pvalue))
        crash = d[d.p < -0.2]
        add("1 폭락 뒤 면적", "20% 넘게 폭락한 해 다음의 평균 면적 변화", item, len(crash), crash.da.mean() * 100, "%", note="비교: 나머지 해 %.1f%%" % (d[d.p >= -0.2].da.mean() * 100))
    b = H.pork_base()
    mg = (b.price - b.feed)
    m = mg - mg.rolling(36, min_periods=18).mean()
    y = np.log(b.sow.dropna())
    z = pd.DataFrame({"dy": y.diff(4) * 100, "m": m.rolling(12).mean().shift(12).reindex(y.index)}).dropna()
    r, n = ols(z.dy, {"m": z.m * 10}, 4)
    add("1 폭락 뒤 사육", "한 해 전 이익(값-사료)이 10% 높으면 모돈 1년 변화", "pork", n, r.params.m, "%", *r.conf_int(0.1).loc["m"], r.pvalues.m, "분기 자료, 겹침은 HAC 4분기")


def storage():
    """2. 지난 연산 손익 → 조기 출고."""
    r = D.release()
    lm = {}
    for c in range(2011, 2027):
        o = pd.Timestamp(c, 10, 25)
        try:
            s = F.state_at(o)
            lm[c] = (s.last_margin, s.price - s.cost)
        except Exception:  # noqa: BLE001  자료가 없는 첫 해들
            continue
    for m in (9, 11, 2):
        g = r[(r.m == m) & r.frac.notna()].set_index("crop_year")
        n = {y: [np.interp(g.sd[y], [0, 30, *h.sd, 305], [0, .01, *h.frac, 1.0]) for c, h in r[r.crop_year.between(y - 5, y - 1)].dropna(subset=["frac"]).sort_values("sd").groupby("crop_year") if len(h) >= 3] for y in g.index}
        d = pd.DataFrame([{"dev": (g.frac[y] - np.mean(n[y])) * 100, "loss": lm[y][0], "aut": lm[y][1]} for y in g.index if y in lm and n[y]])
        a = S.pearsonr(d.loss, d.dev)
        rr, k = ols(d.dev, {"loss": d.loss * 10})
        add("2 저장 손실 뒤 조기 출고", f"지난 연산 이익이 10% 낮으면 {m}월 말 누적 출고율 변화", "onion", k, -rr.params.loss, "%p", *sorted(-np.array(rr.conf_int(0.1).loc["loss"])), rr.pvalues.loss, "상관 %.2f" % a[0])
        lose, win = d[d.loss < 0], d[d.loss >= 0]
        add("2 저장 손실 뒤 조기 출고", f"{m}월 말에 평년보다 빨리 낸 비율: 손실 뒤 {len(lose)}해 대 이익 뒤 {len(win)}해", "onion", len(d), (lose.dev > 0).mean() * 100 - (win.dev > 0).mean() * 100, "%p", p=S.fisher_exact([[int((lose.dev > 0).sum()), int((lose.dev <= 0).sum())], [int((win.dev > 0).sum()), int((win.dev <= 0).sum())]])[1], note=f"{(lose.dev > 0).mean() * 100:.0f}% 대 {(win.dev > 0).mean() * 100:.0f}%")


def expect():
    """3·4. 기대 → 공급."""
    b, r = D.onion_behav(), D.release().dropna(subset=["frac"]).sort_values(["crop_year", "sd"])
    r["step"] = r.groupby("crop_year").frac.diff()
    r["day"] = r.groupby("crop_year").sd.diff()
    r["rate"] = r.step / r.day / (1 - r.groupby("crop_year").frac.shift())
    r = r.dropna(subset=["rate"])
    r["dev"] = np.log(r.rate.clip(lower=1e-5)) - np.log(r.groupby("m").rate.transform("median").clip(lower=1e-5))
    n = lambda t, d: float(((b.type == t) & (b["pub"] <= d - pd.Timedelta(days=15)) & (b["pub"] > d - pd.Timedelta(days=50))).sum())
    for t, w, q in (("price_expect_up", "월보에 '오를 것으로 기대'가 실린 다음 조사 기간의 출고 속도", "3 상승 기대와 공급"), ("price_expect_down", "월보에 '내릴 것으로 우려'가 실린 다음 조사 기간의 출고 속도", "4 하락 우려와 집단 출하")):
        x = np.array([n(t, d) > 0 for d in r.as_of])
        d = r.dev.to_numpy()
        u = S.mannwhitneyu(d[x], d[~x]) if x.sum() > 3 else None
        add(q, w, "onion", len(r), (np.exp(np.median(d[x])) / np.exp(np.median(d[~x])) - 1) * 100 if x.sum() else np.nan, "%", p=u.pvalue if u else np.nan, note=f"실린 달 {x.sum()}, 안 실린 달 {(~x).sum()}")
    k = H.pork_base()
    y = np.log(k.kill / k.wd)
    dev = pd.Series([y.get(m, np.nan) - H.norm(y, m, m - 1) for m in k.index], k.index)
    mom = k.price.diff()
    sea = pd.Series([H.norm(mom, m, m - 1) for m in k.index], k.index)
    un = mom - sea
    z = pd.DataFrame({"y": (dev - dev.shift(1)) * 100, "dn": un.shift(1).clip(upper=0) * 10, "up": un.shift(1).clip(lower=0) * 10, "lag": dev.shift(1) * 100}).dropna()
    rr, m = ols(z.y, {c: z[c] for c in ("dn", "up", "lag")}, 6)
    add("4 하락 우려와 집단 출하", "지난달 값이 평소보다 10% 더 내렸으면 이번 달 하루 도축", "pork", m, -rr.params.dn, "%", *sorted(-np.array(rr.conf_int(0.1).loc["dn"])), rr.pvalues.dn, "양수면 내릴 때 더 냄. 월 자료")
    add("3 상승 기대와 공급", "지난달 값이 평소보다 10% 더 올랐으면 이번 달 하루 도축", "pork", m, rr.params.up, "%", *rr.conf_int(0.1).loc["up"], rr.pvalues.up, "음수면 오를 때 미룸. 월 자료")
    s = pd.read_parquet(D.W / "r10start/baseline/series8.parquet")
    s = s[s.key == "pork"].set_index("date").sort_index()
    w = pd.DataFrame({"h": np.log(s.heads.resample("W").sum()), "p": s.x.resample("W").mean()}).dropna()
    w = w[w.h > 6]
    e = lambda c: w[c] - w[c].rolling(9, center=False).mean()
    z = pd.DataFrame({"y": w.h.diff().clip(-.5, .5) * 100, "dn": w.p.diff().shift(1).clip(upper=0) * 10, "up": w.p.diff().shift(1).clip(lower=0) * 10, "l": e("h").shift(1) * 100}).dropna()
    rr, m = ols(z.y, {c: z[c] for c in ("dn", "up", "l")}, 4)
    add("4 하락 우려와 집단 출하", "지난주 경락가가 10% 내렸으면 이번 주 경매 마릿수", "pork", m, -rr.params.dn, "%", *sorted(-np.array(rr.conf_int(0.1).loc["dn"])), rr.pvalues.dn, "주 자료. 경매 마릿수는 전체 도축의 일부")
    add("3 상승 기대와 공급", "지난주 경락가가 10% 올랐으면 이번 주 경매 마릿수", "pork", m, rr.params.up, "%", *rr.conf_int(0.1).loc["up"], rr.pvalues.up, "주 자료")


def asym():
    """5. 비대칭 전가와 그 원인 후보(재고, 이윤 여유)."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "r10"))
    import cut10 as K
    import cut11 as C

    week, _ = K.load(D.W / "r10/parts.csv")
    car = C.daily_car()
    cw = np.log(np.exp(car).groupby((car.index - pd.to_timedelta(car.index.day_of_week, unit="D")).normalize()).mean()).reindex(week.index)
    st = C.stocks()
    for part in [*K.FIVE, "10부위"]:
        z = []
        for p in (week.columns if part == "10부위" else [part]):
            w = week[p]
            d4, c4 = w - w.shift(4), cw - cw.shift(4)
            mar = (w - cw) - (w - cw).rolling(52, min_periods=20).mean()
            s = pd.Series([st[p].get((t.to_period("M") - 2), np.nan) for t in week.index], week.index)
            z.append(pd.DataFrame({"y": d4, "c": c4, "mar": mar.shift(4), "s": s.shift(4)}))
        z = pd.concat(z).dropna(subset=["y", "c", "mar"])
        r, n = ols(z.y, {"up": z.c.clip(lower=0), "dn": z.c.clip(upper=0)}, 8)
        t = r.t_test("up = dn")
        add("5 비대칭 전가", "경락가가 오를 때 4주 전가율 - 내릴 때 4주 전가율", part, n, (r.params.up - r.params.dn) * 100, "%p", *(np.array(t.conf_int(0.1))[0] * 100), float(t.pvalue), "오를 때 %.0f%%, 내릴 때 %.0f%%. 4주 겹침 HAC" % (r.params.up * 100, r.params.dn * 100))
        if part == "10부위":
            for name, c in (("부위 이윤이 평소보다 얇을 때", z.mar < 0), ("부위 이윤이 두꺼울 때", z.mar >= 0), ("재고가 평소보다 많을 때", z.s > 0), ("재고가 적을 때", z.s <= 0)):
                q = z[c]
                r, n = ols(q.y, {"up": q.c.clip(lower=0), "dn": q.c.clip(upper=0)}, 8)
                add("5 비대칭 전가", f"{name} 오를 때 - 내릴 때", part, n, (r.params.up - r.params.dn) * 100, "%p", p=float(r.t_test("up = dn").pvalue), note="오를 때 %.0f%%, 내릴 때 %.0f%%" % (r.params.up * 100, r.params.dn * 100))


if __name__ == "__main__":
    for f in (area, storage, expect, asym):
        f()
    t = pd.DataFrame(ROWS)
    t.to_csv(D.W / "r11/hypo11.csv", index=False)
    print(t.round(3).to_string())
