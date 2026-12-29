"""10차 전국 도매시장: 가락과 다섯 시장(강서, 부산 엄궁, 대구 북부, 광주 각화, 대전 오정)의 정산 물량으로 공급·선행 시장·산지를 본다.

    python scripts/research/r10/market10.py --w <작업 폴더>    # market_share.csv, market_lead.csv, market_fc.csv, market_value.csv, market_origin.csv

- 여섯 시장의 합은 전국 출하량이 아니다(전국 공영도매시장은 32곳). 한 시장에서 팔린 물건이 다른 시장으로 옮겨 다시 거래되면 두 번 잡힐 수 있고, 자료에 거래 상대가 없어 떼어 낼 수 없다. 그래서 물량의 '전년 대비'만 쓴다.
- 정산 물량은 늦게 채워진다(가락 2026-12-18 값이 일주일 사이 528톤 → 5,888톤). 가격 모델 시험에는 12일 전 값까지만 쓴다.
- 단위가 틀린 13줄과, 큰 법인의 자료가 통째로 빠진 시장·날(357건)은 뺀다.
- 2019-08부터라 개발 기간에 고를 표본이 없다. 방법을 채점 전에 하나로 고정하고 2022-01부터 한 번 채점한다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from frame9 import VOL
from score7 import block_ci, block_p
from supply9 import ITEMS

MARKET = {"110001": "서울 가락", "110008": "서울 강서", "210001": "부산 엄궁", "220001": "대구 북부", "240001": "광주 각화", "250001": "대전 오정"}
VLAG = 12


def read(raw: Path) -> pd.DataFrame:
    bad = pd.read_csv(raw / "market_volume/suspect_unit_rows.csv", dtype=str)
    drop = set(zip(bad.market, bad.date, bad["item"]))
    miss = pd.read_csv(raw / "market_volume/missing_corp_days.csv", dtype=str)
    miss_day = set(zip(miss.market, pd.to_datetime(miss.date).dt.strftime("%Y-%m-%d")))
    parts = []
    names = {v[0] for v in ITEMS.values()}
    for f in [*sorted((raw / "market_volume").glob("*_20*.csv.gz")), *sorted((raw / "garak_volume").glob("20*.csv.gz"))]:
        d = pd.read_csv(f, dtype={"market": str})
        if "market" not in d:
            d["market"] = "110001"
        d = d[d["item"].isin(names) & (d.date >= "2019-07-01")]
        k = list(zip(d.market, d.date, d["item"]))
        d = d[np.array([x not in drop and x[:2] not in miss_day for x in k], bool)]
        for key, (item, cond) in ITEMS.items():
            q = d[d["item"] == item]
            if cond:
                hit = q.variety.astype(str).str.contains(cond.lstrip("~"))
                q = q[~hit if cond[0] == "~" else hit]
            if len(q):
                parts.append(q.assign(key=key)[["key", "market", "date", "sido", "kg", "amount"]])
    d = pd.concat(parts)
    d["date"] = pd.to_datetime(d.date)
    return d


def daily(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["key", "market", "date"], as_index=False)[["kg", "amount"]].sum()
    return g[(g.kg > 0) & (g.amount > 0)]


def share(g: pd.DataFrame) -> pd.DataFrame:
    q = g[g.date >= "2025-01-01"].groupby(["key", "market"]).kg.sum().unstack()
    return (q.div(q.sum(axis=1), axis=0) * 100).rename(columns=MARKET).reset_index()


def lead(g: pd.DataFrame) -> pd.DataFrame:
    """주별 단가 변화: 다른 시장의 지난주 벌어짐이 이 시장의 이번 주 변화를 얼마나 설명하나(공적분 조정). 큰 쪽이 따라가는 시장이다. 그리고 하루 단위 앞선 상관."""
    rows = []
    for key, q in g.groupby("key"):
        q = q.assign(w=q.date.dt.to_period("W"))
        s = q.groupby(["w", "market"])[["kg", "amount"]].sum()
        p = np.log(s.amount / s.kg).unstack().dropna(how="all")
        day = q.assign(p=np.log(q.amount / q.kg)).pivot(index="date", columns="market", values="p").sort_index()
        if "110001" not in p:
            continue
        for m in p.columns.drop("110001"):
            z = p[["110001", m]].dropna()
            if len(z) < 150:
                continue
            gap = z["110001"] - z[m]
            gap = gap - gap.rolling(52, min_periods=20).mean()
            dg, dm = z["110001"].diff().shift(-1), z[m].diff().shift(-1)
            ok = gap.notna() & dg.notna()
            fit = lambda y, ok=ok, gap=gap: np.polyfit(gap[ok], y[ok].clip(-0.6, 0.6), 1)[0]
            c = day[["110001", m]].dropna().diff().dropna()
            rows.append({"key": key, "market": MARKET[m], "weeks": int(ok.sum()), "garak_moves_to_other": -fit(dg), "other_moves_to_garak": fit(dm), "corr_same_day": c.corr().iat[0, 1], "corr_garak_leads_1d": c["110001"].corr(c[m].shift(-1)), "corr_other_leads_1d": c[m].corr(c["110001"].shift(-1)),
                         "price_gap_pct": np.expm1((z[m] - z["110001"]).median()) * 100})
    return pd.DataFrame(rows)


def yoy(g: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """줄마다 날짜 × (가락, 나머지 다섯, 여섯 합)의 28일·7일 물량 전년 대비(로그). 시장이 쉰 날과 자료가 빠진 날은 시장별 영업일 평균으로 다룬다."""
    out = {}
    cal = pd.date_range("2019-07-01", g.date.max())
    for key, q in g.groupby("key"):
        kg = q.pivot(index="date", columns="market", values="kg").reindex(cal)
        r = pd.DataFrame(index=cal)
        for n in (7, 28):
            m = kg.rolling(n, min_periods=max(3, n // 3)).mean()
            ly = m.shift(364)
            ok = m.notna() & ly.notna()
            for name, cols in (("garak", ["110001"]), ("rest", [c for c in kg if c != "110001"]), ("all", list(kg))):
                cols = [c for c in cols if c in kg]
                a, b = m[cols].where(ok[cols]).sum(axis=1, min_count=1), ly[cols].where(ok[cols]).sum(axis=1, min_count=1)
                r[f"{name}{n}"] = np.log(a / b).clip(-1.5, 1.5)
        out[key] = r
    return out


def value(g: pd.DataFrame, w: Path) -> pd.DataFrame:
    """고정한 방법: 오차(정답 - c10)를 '가락만' 또는 '가락 + 다섯 시장' 물량의 전년 대비(7·28일)로 부류 공통 릿지 + 품목 몫. 분기마다 다시 배움."""
    yy, rows = yoy(g), []
    for t in ("d7", "d30", "m1"):
        e = pd.read_parquet(w / f"r10/walk/{t}.parquet", columns=["key", "kind", "date", "y", "known", "lgb", "lgbr", "rid", "krid"])
        e["p"] = e[["lgb", "lgbr", "rid", "krid"]].mean(axis=1)
        e = e[e.key.isin(VOL) & (e.date >= "2020-08-15") & (e.kind != "var")].dropna(subset=["p"]).reset_index(drop=True)
        x = pd.DataFrame(np.nan, e.index, ["garak7", "garak28", "rest7", "rest28"])
        for key, i in e.groupby("key").groups.items():
            if VOL[key] in yy:
                x.loc[i] = yy[VOL[key]].reindex(e.date[i] - pd.Timedelta(days=VLAG))[x.columns].to_numpy()
        ok = x.notna().all(axis=1)
        e, x = e[ok].reset_index(drop=True), x[ok].reset_index(drop=True)
        s = e[e.known < "2022-01-01"].assign(a=lambda d: (d.y - d.p).abs()).groupby("key").a.mean()
        size = e.key.map(s).to_numpy()
        z = ((e.y - e.p) / size).clip(-4, 4)
        dum = pd.get_dummies(e.key).to_numpy(float)
        for name, cols in (("garak_only", ["garak7", "garak28"]), ("six_markets", list(x.columns))):
            v = x[cols].to_numpy()
            X = np.column_stack([v, *[0.4 * dum * v[:, [i]] for i in range(v.shape[1])]])
            add = np.full(len(e), np.nan)
            for qtr in pd.period_range("2022-01", e.date.max(), freq="Q"):
                tr, te = (e.known < qtr.start_time) & z.notna(), (e.date >= qtr.start_time) & (e.date <= qtr.end_time)
                if tr.sum() > 1000 and te.any():
                    add[te] = Ridge(alpha=200).fit(X[tr], z[tr]).predict(X[te])
            e[name] = e.p + add * size
        q = e.dropna(subset=["y", "six_markets"])
        for key, h in [*q.groupby("key"), ("전체", q)]:
            b = (h.date + pd.Timedelta(days={"d7": 7, "d30": 30, "m1": 30}[t])).dt.to_period("M").astype(str).to_numpy()  # 정답이 있는 달
            ap = {c: np.abs(np.expm1(h[c] - h.y)).to_numpy() * 100 for c in ("p", "garak_only", "six_markets")}
            r = {"key": key, "target": t, "n": len(h), "c10": ap["p"].mean(), "garak_only": ap["garak_only"].mean(), "six_markets": ap["six_markets"].mean()}
            for c in ("garak_only", "six_markets"):
                lo, hi = block_ci(b, ap[c] - ap["p"])
                r |= {f"{c}_ci_low": lo, f"{c}_ci_high": hi, f"{c}_p": block_p(b, ap[c] - ap["p"])}
            rows.append(r)
    return pd.DataFrame(rows)


def volume_fc(g: pd.DataFrame) -> pd.DataFrame:
    """여섯 시장 물량 합의 예측: 앞으로 7일과 다음 28일(영업일 평균). 최근 7일, 작년 같은 때, 작년 × 최근 전년비, 셋의 평균. 물량은 12일 늦게 공개되므로 최근 값은 그만큼 앞의 것만 쓴다."""
    rows = []
    cal = pd.date_range("2019-07-01", g.date.max())
    for key, q in g.groupby("key"):
        for name, sel in (("가락", q[q.market == "110001"]), ("여섯 시장", q)):
            kg = sel.groupby("date").kg.sum().reindex(cal)
            for n in (7, 28):
                m = np.log(kg.rolling(n, min_periods=max(3, n // 3)).mean())
                m28 = np.log(kg.rolling(28, min_periods=9).mean())
                f = pd.DataFrame({"y": m.shift(-n), "recent": m.shift(VLAG), "last_year": m.shift(364 - n), "ly_x_recent": m.shift(364 - n) + (m28 - m28.shift(364)).shift(VLAG)})
                f["mean3"] = f[["recent", "last_year", "ly_x_recent"]].mean(axis=1)
                f = f[(f.index >= "2022-01-01") & (f.index <= cal[-1] - pd.Timedelta(days=n + VLAG)) & (f.index.day_of_week < 5)].dropna()
                if len(f) > 300:
                    e = {c: np.abs(np.expm1(f[c] - f.y)).clip(upper=3).mean() * 100 for c in ("recent", "last_year", "ly_x_recent", "mean3")}
                    rows.append({"key": key, "scope": name, "days": n, "n": len(f), **e})
    return pd.DataFrame(rows)


def origin(d: pd.DataFrame) -> pd.DataFrame:
    """산지: 최근 1년 여섯 시장 물량에서 가장 큰 시도 셋의 몫과, 달마다 1위 산지가 바뀌는 횟수."""
    q = d[(d.date >= d.date.max() - pd.Timedelta(days=365)) & d.sido.notna()]
    rows = []
    for key, g in q.groupby("key"):
        s = g.groupby("sido").kg.sum().sort_values(ascending=False)
        m = g.assign(m=g.date.dt.month).groupby(["m", "sido"]).kg.sum().unstack().idxmax(axis=1)
        rows.append({"key": key, **{f"top{i + 1}": s.index[i] for i in range(min(3, len(s)))}, "top1_pct": s.iloc[0] / s.sum() * 100, "top3_pct": s.iloc[:3].sum() / s.sum() * 100, "top_by_month": " ".join(f"{i}:{v}" for i, v in m.items())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    d = read(a.w / "data/raw")
    g = daily(d)
    out = a.w / "r10"
    s = share(g)
    s.round(1).to_csv(out / "market_share.csv", index=False)
    print(s.round(0).head(6).to_string())
    print(g.groupby("market").date.agg(["min", "max", "nunique"]).to_string())
    if not a.check:
        for n, t in (("lead", lead(g)), ("fc", volume_fc(g)), ("value", value(g, a.w)), ("origin", origin(d))):
            t.round(4).to_csv(out / f"market_{n}.csv", index=False)
            print(n, "\n", (t[t.key == "전체"] if n == "value" else t.head(5)).round(3).to_string())
