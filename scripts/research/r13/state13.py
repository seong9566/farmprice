"""미래 시장 상태 예측(H7)과 '상태를 먼저 예측한 뒤 가격을 예측하면 나아지는가'.

    python scripts/research/r13/state13.py month    # 월별 상태 변수 스물 남짓, 1·2·3·6개월 앞 -> state13_month.csv, state13_pred.parquet
    python scripts/research/r13/state13.py grade    # 경매 마릿수·등급 비율, 30일 앞 -> state13_grade.csv
    python scripts/research/r13/state13.py price    # 직접 / 상태를 거친 / 상태를 미리 안다고 친 가격 예측 -> state13_price.csv

상태 값은 공표일(known)이 지나야 쓴다. 관세청·통계는 다음 달 중순(45일), 도축·재고는 45일, 환율·국제 값은 다음 달 초.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from common13 import B, OUT, RAW, W, ape, holm, judge
from sklearn.linear_model import Ridge

VAR = [("beef", "수입량(전체)", "수입"), ("beef", "수입단가(전체)", "수입 단가"), ("pork", "수입량(전체)", "수입"), ("pork", "수입량(냉장)", "수입"), ("pork", "수입단가(전체)", "수입 단가"), ("onion", "수입량(신선)", "수입"), ("garlic", "수입량(전체)", "수입"), ("onion", "수입단가(전체)", "수입 단가"), ("all", "원/달러 환율(월평균)", "환율"), ("beef", "국제 소고기 가격", "국제 값"), ("pork", "생산자물가 양돈용 배합사료", "사료값"), ("beef", "생산자물가 양우용 배합사료", "사료값"), ("all", "생산자물가 산업용 전력", "보관·전기료"), ("all", "국제 옥수수 가격", "사료 원료")]


def load() -> dict[str, pd.DataFrame]:
    f = pd.concat([pd.read_csv(W / f"factors/{n}.csv") for n in ("import", "cost")])
    out = {}
    for i, n, g in VAR:
        d = f[(f["item"] == i) & (f.factor == n)].drop_duplicates("month")
        lag = 45 if n.startswith("수입량") or n.startswith("수입단가") else 0
        m = pd.PeriodIndex(d.month, freq="M")
        k = pd.to_datetime(d.known)
        k = np.maximum(k.to_numpy(), (m.start_time + pd.Timedelta(days=lag)).to_numpy())
        out[f"{i}|{n}|{g}"] = pd.DataFrame({"x": np.log(d.value.astype(float).clip(lower=1e-6)).to_numpy(), "known": k}, m).sort_index()
    s = pd.read_csv(RAW / "kmta/slaughter.csv")
    m = pd.PeriodIndex(s.month.astype(str).str[:7], freq="M")
    for c, n in (("pork", "도축 마릿수"), ("hanwoo", "도축 마릿수")):
        out[f"{'beef' if c == 'hanwoo' else c}|{n}|도축"] = pd.DataFrame({"x": np.log(s[c].astype(float)).to_numpy(), "known": (m.end_time.normalize() + pd.Timedelta(days=20)).to_numpy()}, m).sort_index()
    k = pd.read_csv(RAW / "kmta/pork_stock.csv")
    for o, g in k.groupby("origin"):
        t = g.groupby("month").ton.sum()
        m = pd.PeriodIndex(t.index, freq="M")
        out[f"pork|{o} 재고|재고"] = pd.DataFrame({"x": np.log(t.to_numpy()), "known": (m.end_time.normalize() + pd.Timedelta(days=45)).to_numpy()}, m)
    v = pd.read_parquet(W / "r9/volume9.parquet")
    for i in ("onion", "clove", "apple", "pear"):
        t = v[v.key == i].set_index("date").kg.groupby(lambda d: d.to_period("M")).sum()
        t = t[t > 0].iloc[:-1]
        out[f"{i}|가락 반입량|도매시장 반입"] = pd.DataFrame({"x": np.log(t.to_numpy()), "known": (t.index.end_time.normalize() + pd.Timedelta(days=2)).to_numpy()}, t.index)
    return out


def month() -> None:
    rows, preds = [], []
    for name, d in load().items():
        x = d.x.asfreq("M")
        kn = d.known.reindex(x.index)
        orig = pd.period_range(max(x.index[0] + 40, pd.Period("2014-01", "M")), x.index[-1], freq="M")
        for h in (1, 2, 3, 6):
            tab = []
            for o in pd.period_range(x.index[0] + 25, x.index[-1], freq="M"):
                day = o.start_time + pd.Timedelta(days=21)                          # 그달 22일
                ok = x.where(kn <= day).loc[:o]
                if ok.last_valid_index() is None:
                    continue
                l = ok.last_valid_index()
                g = o + h
                f = {"o": o, "g": g, "y": x.get(g, np.nan), "gk": kn.get(g, pd.NaT), "last": ok[l], "ly": ok.get(g - 12, np.nan), "yoy": ok[l] - ok.get(l - 12, np.nan), "m1": ok[l] - ok.get(l - 1, np.nan), "m3": ok[l] - ok.get(l - 3, np.nan), "avg12": ok.loc[l - 11:l].mean(), "sea": np.nanmean([ok.get(g - 12 * j, np.nan) - ok.get(l - 12 * j, np.nan) for j in (1, 2, 3)]) if (l - 12) in ok.index else np.nan}
                tab.append(f)
            t = pd.DataFrame(tab).dropna(subset=["last", "ly", "yoy", "sea"])
            if len(t) < 40:
                continue
            t["n_last"], t["n_ly"], t["n_seas"] = t["last"], t.ly, t["last"] + t.sea
            F = lambda q: np.column_stack([q.sea, q.ly - q["last"], q.yoy, q.m1, q.m3, q.avg12 - q["last"]])
            t["model"] = np.nan
            for i, r in enumerate(t.itertuples()):
                day = r.o.start_time + pd.Timedelta(days=21)
                a = t[(t.gk <= day) & t.y.notna()].iloc[:]
                a = a[a.o < r.o]
                if len(a) >= 24:
                    m = Ridge(alpha=0.5).fit(F(a), np.clip(a.y - a["last"], -1.5, 1.5))
                    t.loc[t.index[i], "model"] = r.last + m.predict(F(t.iloc[[i]]))[0]
            v = t[t.model.notna() & t.y.notna()]
            b = v[v.g.between(pd.Period(B[0], "M"), pd.Period(B[1], "M"))]
            if len(b) < 24:
                continue
            a = v[v.g < pd.Period(B[0], "M")]
            nv = ["n_last", "n_ly", "n_seas"]
            best = min(nv, key=lambda c: ape((a if len(a) >= 12 else b)[c], (a if len(a) >= 12 else b).y).mean())
            j = judge(b.model, b[best], b.y, b.g.astype(str), h if h > 1 else 1)
            yr = b.groupby(b.g.dt.year).apply(lambda q: ape(q.model, q.y).mean())
            rows.append({"variable": name, "h_month": h, "n": len(b), "naive": best, "mape": j["cand"], "naive_mape": j["ref"], "gain_pct": j["gain_pct"], "p": j["p"], "years_won": j["years_won"], "direction_pct": float((np.sign(b.model - b["last"]) == np.sign(b.y - b["last"])).mean() * 100), "worst_year": yr.max(), "best_year": yr.min()})
            preds.append(b.assign(variable=name, h=h)[["variable", "h", "o", "g", "y", "model", "last", *nv]].astype({"o": str, "g": str}))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r.to_csv(OUT / "state13_month.csv", index=False)
    pd.concat(preds).to_parquet(OUT / "state13_pred.parquet")
    print(r.round(3).to_string())


def grade() -> None:
    from live12_model import wide

    rows = []
    for i, sh in (("beef", ["share_1++", "share_1+"]), ("pork", ["share_1+", "share_1"])):
        w = wide(RAW / "ekape_auction_recent" / i, i)
        for c in sh:
            x = w[c].rolling(10, min_periods=5).mean()
            f = pd.DataFrame({"x": x, "m30": w[c].rolling(60, min_periods=30).mean(), "ly": x.reindex(x.index - pd.Timedelta(days=364), method="ffill").to_numpy()})
            full = w[c].reindex(pd.date_range(w.index[0], w.index[-1]))
            f["y"] = full[::-1].rolling(30, min_periods=10).mean()[::-1].shift(-1).reindex(f.index)
            f.loc[f.index > w.index[-1] - pd.Timedelta(days=30), "y"] = np.nan
            f = f.dropna(subset=["x", "m30"])
            f["ly"] = f.ly.fillna(f.x)
            f["model"] = np.nan
            for s in pd.date_range(f.index[0] + pd.Timedelta(days=400), f.index[-1], freq="MS"):
                a = f[(f.index < s - pd.Timedelta(days=31)) & f.y.notna()]
                z = (f.index >= s) & (f.index < s + pd.offsets.MonthBegin(1))
                if len(a) > 120 and z.any():
                    X = lambda q: q[["x", "m30", "ly"]].to_numpy()
                    f.loc[z, "model"] = Ridge(alpha=0.05).fit(X(a), a.y).predict(X(f[z]))
            v = f.dropna(subset=["model", "y"])
            v = v[v.index >= "2022-01-01"]
            rows.append({"variable": f"{i}|{c}|등급 비율", "n": len(v), "mae_pp": (v.model - v.y).abs().mean() * 100, "naive_mae_pp": (v.x - v.y).abs().mean() * 100, "avg60_mae_pp": (v.m30 - v.y).abs().mean() * 100, "sd_pp": v.y.std() * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "state13_grade.csv", index=False)
    print(r.round(2).to_string())


def price() -> None:
    """바탕은 13차 나무(해마다 다시 배움). 남은 오차를 '앞으로 30일 물량이 평소 계절보다 얼마나 많나'로 줄인다. 품목마다의 기울기는 부류 평균으로 줄여 추정."""
    b = pd.read_parquet(W / "r12/behav_ship.parquet")
    rows = []
    for t, h, hv in (("d7", 7, 7), ("d30", 30, 30), ("m1", 45, 30)):
        d = pd.read_parquet(OUT / f"learn_tree_{t}.parquet", columns=["key", "date", "now", "y", "known", "해마다"]).rename(columns={"해마다": "direct"})
        q = b[b.h == hv].assign(s_pred=lambda x: x.beh12 - x.norm.fillna(x.avg), s_true=lambda x: x.y - x.norm.fillna(x.avg), s_now=lambda x: x["last"] - x.avg)[["key", "date", "s_pred", "s_true", "s_now"]]
        d = d.merge(q, on=["key", "date"])
        d["goal"] = ((d.date + pd.Timedelta(days=h)).dt.to_period("M") if t != "m1" else d.date.dt.to_period("M") + 1).astype(str)
        for c in ("s_pred", "s_true", "s_now"):
            d[c] = d[c].clip(-1, 1).fillna(0)
        out = {"via": d.direct.copy(), "perfect": d.direct.copy()}
        for s in pd.date_range("2021-07-01", d.date.max(), freq="QS"):
            a = d[(d.known < s) & d.y.notna() & (d.date + pd.Timedelta(days=hv + 3) < s)]
            z = d[(d.date >= s) & (d.date < s + pd.offsets.QuarterBegin(startingMonth=1))]
            if len(a) < 2000 or z.empty:
                continue
            e = (a.y - a.direct).clip(-0.6, 0.6)
            for nm, c in (("via", "s_pred"), ("perfect", "s_true")):
                g = float((a[c] * e).sum() / ((a[c] ** 2).sum() + 1))
                k = a.assign(xy=a[c] * e, xx=a[c] ** 2).groupby("key")[["xy", "xx"]].sum()
                pr = k.xx.median()
                sl = (k.xy + g * pr) / (k.xx + pr)
                out[nm].loc[z.index] = z.direct + z.key.map(sl).fillna(g) * z[c]
        d["via"], d["perfect"] = out["via"], out["perfect"]
        d.to_parquet(OUT / f"state13_path_{t}.parquet")
        v = d[d.goal.between(*B) & d.y.notna()]
        grp = {"31개 품목과 축산 전체": v, "양파·깐마늘·사과·배": v[v.key.isin(["onion", "clove", "apple", "pear"])], "돼지": v[v.key == "pork"], "한우": v[v.key == "beef"], "과채류": v[v.key.isin(["aehobak", "cucumber_chwi", "cucumber_dadagi", "tomato", "cherry", "pepper_cheongyang", "pepper_green", "pepper_oimat", "eggplant", "paprika", "strawberry", "watermelon", "chamoe"])]}
        for n, g in grp.items():
            if len(g) < 100:
                continue
            for c in ("via", "perfect"):
                rows.append({"target": t, "group": n, "path": {"via": "상태를 예측한 뒤 가격", "perfect": "실제 상태를 안다고 침(실전 불가)"}[c], **judge(g[c], g.direct, g.y, g.goal)})
    r = pd.DataFrame(rows)
    i = r.path.str.startswith("상태")
    r.loc[i, "p_holm"] = holm(r.p[i])
    r.to_csv(OUT / "state13_price.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("month", "grade", "price"))
    {"month": month, "grade": grade, "price": price}[ap.parse_args().cmd]()
