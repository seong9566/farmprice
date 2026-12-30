"""정육점의 돼지 부분육 구매(H10): 여덟 가지 방법을 같은 수요·같은 비용으로 견준다. 가상 실험이며 실제 매장의 절감액이 아니다.

    python scripts/research/r13/purchase13.py      # purchase13.csv, purchase13_week.parquet, purchase13_sens.csv, purchase13_gap.csv

값의 뜻을 나눈다.
  경락가: 도매시장에서 한 마리(탕박 kg)가 팔린 값.   부분육 도매가: 뼈와 기름을 떼고 나눈 부위를 가공업체가 파는 값(축산물품질평가원 주간 값, 아흐레 늦게 공개).
  매장 매입가: 도매가 + 배송·유통 마진(가정 8%). 가게마다 다르고 공개 자료가 없다.
월요일마다 무엇을 얼마나 살지 정한다. 그때 아는 것은 공개된 마지막 주의 도매가(아흐레 지연)와 어제까지의 경락가다. 내는 값은 그 주의 실제 값이다.
고르는 기간 2021-07~2023-12(문턱), 채점 2024-01~2026-11. 목표 비교 기준은 '주 1회 고정 주기'다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from common13 import OUT, W, holm
from sklearn.linear_model import Ridge

FIVE = {"삼겹살": 60.0, "목심": 30.0, "앞다리": 45.0, "뒷다리": 25.0, "등심": 15.0}      # 주당 필요량(kg, 작은 정육점 가정)
SPLIT = pd.Timestamp("2024-01-01")
F = ["f7", "f14", "dcar", "dcar1", "gap", "mom", "sea"]


@dataclass(frozen=True)
class Shop:
    margin: float = 0.08        # 도매가에 얹는 유통 마진
    keep: float = 21.0          # 냉장 보관비(원/kg/주)
    shrink: float = 0.007       # 드립 감모(주)
    rate: float = 0.06          # 자금 비용(연)
    drop: float = 20000.0       # 배송 한 번(여러 부위를 함께)
    life: int = 2               # 살 수 있는 가장 긴 분량(주). 냉장 진공육 2주
    short: float = 1.15         # 모자라 급히 살 때의 배수
    dsd: float = 0.10           # 주간 수요의 흔들림
    safe: float = 0.10          # 안전 재고(주)


def table() -> pd.DataFrame:
    """날짜 × 부위: 그 주의 값(x), 한 주·두 주 뒤 값, 그날 아는 특징, 앞 자료로만 배운 '지금 값·한 주 뒤·두 주 뒤' 예측과 오차 크기."""
    c = pd.read_parquet(W / "r10/cut10_2026-11.parquet")
    c = c[c.part.isin(FIVE) & (c.date.dt.dayofweek == 0)]                  # 표에는 22일 같은 기준일도 섞여 있다. 월요일만
    a = c[c.target == "w7"].set_index(["part", "date"])
    b = c[c.target == "w14"].set_index(["part", "date"])
    d = a[["last", "dcar", "dcar1", "gap", "mom", "sea", "actual"]].rename(columns={"actual": "y1"}).copy()
    d["f7"], d["f14"] = a.c10 - a["last"], b.c10 - a["last"]
    d["y2"] = b.actual
    d = d.reset_index().sort_values(["part", "date"])
    g = c[c.target == "w7"].dropna(subset=["actual"]).assign(date=lambda q: pd.to_datetime(q.goal)).drop_duplicates(["part", "date"])
    d = d.merge(g[["part", "date", "actual"]].rename(columns={"actual": "x"}), on=["part", "date"], how="left")   # 월요일이 빠진 주가 있어 줄 순서가 아니라 날짜로 붙인다
    d["pub"] = d.date + pd.Timedelta(days=21 + 9 + 6)                     # 두 주 뒤 값까지 공개된 날
    for t in ("x", "y1", "y2"):
        d[f"p_{t}"], d[f"s_{t}"] = np.nan, np.nan
    d[F] = d[F].fillna(0)
    for s in pd.date_range("2022-01-01", d.date.max(), freq="QS"):
        tr, z = d[(d["pub"] < s) & d[["y1", "y2", "x", "last"]].notna().all(axis=1)], (d.date >= s) & (d.date < s + pd.offsets.QuarterBegin(startingMonth=1))
        if len(tr) < 80 or not z.any():
            continue
        for t in ("x", "y1", "y2"):
            m = Ridge(alpha=0.02).fit(tr[F], tr[t] - tr["last"])
            d.loc[z, f"p_{t}"] = d.loc[z, "last"] + m.predict(d.loc[z, F])
            e = (tr[t] - tr["last"] - m.predict(tr[F])).groupby(tr.part).std()
            d.loc[z, f"s_{t}"] = d.loc[z, "part"].map(e)
    d["ma8"] = d.groupby("part")["last"].transform(lambda v: v.rolling(8, min_periods=4).mean())
    d["ma4"] = d.groupby("part")["last"].transform(lambda v: v.rolling(4, min_periods=2).mean())
    d["ma12"] = d.groupby("part")["last"].transform(lambda v: v.rolling(12, min_periods=6).mean())
    return d


def hold(b: Shop, p: np.ndarray) -> np.ndarray:
    """한 주 먼저 사 두는 값(원/kg)."""
    return b.keep + p * (b.shrink + b.rate / 52)


def targets(d: pd.DataFrame, b: Shop, how: str, th: float) -> pd.Series:
    """월요일마다 채워 둘 분량(주). 1 = 이번 주 치만."""
    P = np.exp(d["last"])
    up1 = P * np.expm1(d.p_y1 - d.p_x)                                    # 다음 주 치를 이번 주에 사면 아끼는 값
    if how == "주 1회 고정":
        return pd.Series(1.0, d.index)
    if how == "2주 1회 고정":
        return pd.Series(np.where(d.groupby("part").cumcount() % 2 == 0, 2.0, 0.0), d.index)
    if how == "떨어질 때마다":
        return pd.Series(-1.0, d.index)                                   # 주 두 번, 반씩
    if how == "쌀 때 사기":
        return pd.Series(np.where(d["last"] < d.ma8 - th, 2.0, 1.0), d.index)
    if how == "이동평균":
        return pd.Series(np.where(d.ma4 > d.ma12 + th, 2.0, 1.0), d.index)
    if how == "AI 예측":
        return pd.Series(np.where(up1 - hold(b, P) > th * P, 2.0, 1.0), d.index)
    if how == "급등 경보":
        from scipy.stats import norm

        z = norm.sf((0.02 - (d.p_y1 - d.p_x)) / d.s_y1)                   # 다음 주에 2% 넘게 오를 확률
        return pd.Series(np.where(z > th, 2.0, 1.0), d.index)
    if how == "재고와 위험 함께":
        gain = up1 - hold(b, P) - th * P * d.s_y1                         # 확신이 낮을수록 덜 산다. 이득이 클수록 많이
        return 1.0 + (gain / (0.02 * P)).clip(0, 1)
    if how == "나눠 사기":
        return pd.Series(np.where(up1 - hold(b, P) > th * P, 1.5, 1.0), d.index)
    if how == "다음 주 값을 안다면":
        return pd.Series(np.where(np.exp(d.y1) - np.exp(d.x) > hold(b, np.exp(d.x)), 2.0, 1.0), d.index)
    raise ValueError(how)


GRID = {"쌀 때 사기": (0.0, 0.01, 0.02, 0.04), "이동평균": (0.0, 0.01, 0.02, 0.04), "AI 예측": (0.0, 0.0025, 0.005, 0.01), "급등 경보": (0.2, 0.3, 0.4, 0.5), "재고와 위험 함께": (0.0, 0.1, 0.2, 0.4), "나눠 사기": (0.0, 0.0025, 0.005, 0.01)}
ALL = ["주 1회 고정", "2주 1회 고정", "떨어질 때마다", *GRID, "다음 주 값을 안다면"]


def simulate(d: pd.DataFrame, want: pd.Series, b: Shop, seed: int = 0) -> pd.DataFrame:
    """주마다의 비용. 부위를 함께 배송하므로 배송비는 그 주에 하나라도 사면 한 번이다."""
    rng, w = np.random.default_rng(seed), d.assign(want=want)
    X, Wn = w.pivot(index="date", columns="part", values="x"), w.pivot(index="date", columns="part", values="want")
    parts = list(X.columns)
    need = np.array([FIVE[p] for p in parts])
    dem = need * np.exp(b.dsd * rng.normal(size=X.shape) - b.dsd**2 / 2)
    new, old = np.zeros(len(parts)), np.zeros(len(parts))                 # 이번 주에 산 것, 지난주에 산 것
    rows = []
    for t in range(len(X)):
        p = np.exp(X.to_numpy()[t]) * (1 + b.margin)
        g = Wn.to_numpy()[t]
        twice = g < 0
        lv = np.where(twice, 0.5, np.minimum(np.abs(g), b.life))
        have = new + old
        goal = np.where(lv > 0, (lv + b.safe) * need, 0.0)
        q = np.maximum(0, np.maximum(goal, np.where(have < 0.3 * need, (1 + b.safe) * need, 0) * ~twice) - have)
        q = np.where(q < 0.05 * need, 0, q)
        half = np.where(twice, np.maximum(0, 0.6 * need), 0.0)            # 주중에 한 번 더
        buy = q + half
        drops = float(q.sum() > 0) + float(half.sum() > 0)
        use = np.minimum(dem[t], old)
        waste = old - use                                                 # 두 주 넘긴 것은 버린다
        rest = dem[t] - use
        fresh = new * 0 + buy
        k = np.minimum(rest, new)
        new2, rest = new - k, rest - k
        k = np.minimum(rest, fresh)
        fresh, rest = fresh - k, rest - k
        cost = (buy * p).sum() + (rest * p * b.short).sum() + b.drop * drops
        stock = new2 + fresh
        hold_c = stock.sum() * b.keep + (stock * p).sum() * b.rate / 52
        rows.append({"date": X.index[t], "meat": (buy * p).sum(), "rush": (rest * p * b.short).sum(), "deliver": b.drop * drops, "keep": hold_c, "waste_kg": waste.sum(), "buy_kg": buy.sum(), "use_kg": dem[t].sum(), "short_kg": rest.sum(), "stock_kg": stock.sum(), "cost": cost + hold_c, "stock_val": (stock * p).sum()})
        old, new = new2 * (1 - b.shrink), fresh * (1 - b.shrink)
    r = pd.DataFrame(rows)
    r.loc[r.index[-1], "cost"] -= ((new + old) * p).sum()                 # 남은 고기는 그 주 값으로 셈
    return r


def ceiling(d: pd.DataFrame, b: Shop, life: int) -> float:
    """보관 기간이 life주일 때 앞날을 다 아는 사람이 아낄 수 있는 가장 큰 비율(%). 수요는 고정, 냉동 비용과 품질 손실은 넣지 않는다."""
    X = d.pivot(index="date", columns="part", values="x")
    need = np.array([FIVE[p] for p in X.columns])
    P = np.exp(X.to_numpy()) * (1 + b.margin)
    T, base = len(P), (P * need).sum() + len(P) * b.drop
    C = np.full((life, *P.shape), np.inf)
    for j in range(life):
        p = P.copy()
        for _ in range(j):
            p = p * (1 + b.shrink + b.rate / 52) + b.keep
        C[j, j:] = p[:T - j]
    V, full = {0: 0.0}, (1 << life) - 1
    for t in range(T):
        N = {}
        for s, v in V.items():
            for now in (0, 1):
                m = ((s << 1) | now) & full
                c = np.min([C[j, t] for j in range(life) if m >> j & 1], axis=0) if m else np.array([np.inf])
                if np.isfinite(c).all():
                    k = m & (full >> 1)
                    N[k] = min(N.get(k, np.inf), v + b.drop * now + (c * need).sum())
        V = N
    return (1 - min(V.values()) / base) * 100


def compare(d: pd.DataFrame, b: Shop, seeds: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, z = d[d.date < SPLIT], d[d.date >= SPLIT]
    mean = lambda q, how, th: np.mean([simulate(q, targets(q, b, how, th), b, s).cost.sum() for s in range(seeds)])
    rows, weeks, base = [], [], None
    for how in ALL:
        th = min(GRID[how], key=lambda v: mean(a, how, v)) if how in GRID else 0.0
        S = [simulate(z, targets(z, b, how, th), b, s) for s in range(seeds)]
        w = pd.concat(S).groupby("date").mean()
        w["used"] = w.cost - w.stock_val.diff().fillna(w.stock_val)             # 남은 고기를 그 주 값으로 친 뒤의 비용(합은 같다). 마지막 주는 이미 뺐다
        w.loc[w.index[-1], "used"] = w.cost.iloc[-1] + w.stock_val.iloc[-2]
        base = w if base is None else base
        dif = (base.used - w.used).groupby(w.index.to_period("M")).sum()
        den = base.used.groupby(w.index.to_period("M")).sum()
        rng = np.random.default_rng(0)
        ix = rng.integers(0, len(dif), (10000, len(dif)))
        bs = dif.to_numpy()[ix].sum(1) / den.to_numpy()[ix].sum(1) * 100
        rows.append({"way": how, "th": th, "won_per_kg": w.cost.sum() / w.use_kg.sum(), "saving_pct": dif.sum() / den.sum() * 100, "ci_low": np.quantile(bs, 0.025), "ci_high": np.quantile(bs, 0.975), "p": min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), "waste_pct": w.waste_kg.sum() / w.buy_kg.sum() * 100, "short_pct": w.short_kg.sum() / w.use_kg.sum() * 100, "orders": w.deliver.sum() / b.drop, "stock_weeks": w.stock_kg.mean() / w.use_kg.mean(), "won_month": dif.sum() / len(dif), "weeks": len(w)})
        weeks.append(w.assign(way=how).reset_index())
    r = pd.DataFrame(rows)
    i = r.way.isin(list(GRID))
    r.loc[i, "p_holm"] = holm(r.p[i])
    return r, pd.concat(weeks)


def main() -> None:
    d = table()
    d = d[d.p_y1.notna() & d.x.notna() & (d.date <= "2026-11-30")].reset_index(drop=True)
    r, w = compare(d, Shop())
    r.to_csv(OUT / "purchase13.csv", index=False)
    w.to_parquet(OUT / "purchase13_week.parquet")
    d.to_parquet(OUT / "purchase13_table.parquet")
    print(r.round(3).to_string())
    sens = []
    for nm, b in {"기본": Shop(), "보관 4주(냉동 가능 가정)": Shop(life=2, keep=35), "배송비 절반": Shop(drop=10000), "배송비 두 배": Shop(drop=40000), "보관비 없음": Shop(keep=0, shrink=0), "수요 흔들림 20%": Shop(dsd=0.2, safe=0.2), "마진 15%": Shop(margin=0.15)}.items():
        q, _ = compare(d, b, 3)
        sens.append(q.assign(case=nm if nm != "보관 4주(냉동 가능 가정)" else "보관비 1.7배"))
    pd.concat(sens).to_csv(OUT / "purchase13_sens.csv", index=False)
    print(pd.concat(sens).pivot(index="case", columns="way", values="saving_pct").round(2).to_string())
    lim = pd.DataFrame([{"case": n, "life": k, "max_saving_pct": ceiling(d[d.date >= SPLIT], b, k)} for n, b in {"기본": Shop(), "배송비 5만 원": Shop(drop=50000), "보관비 없음": Shop(keep=0, shrink=0)}.items() for k in (2, 3, 4, 6, 8)])
    lim.to_csv(OUT / "purchase13_ceiling.csv", index=False)
    print(lim.pivot(index="case", columns="life", values="max_saving_pct").round(2).to_string())
    # 경락가와 부분육 도매가가 얼마나 다르게 움직이나, 예측이 얼마나 맞나
    z = d[d.date >= SPLIT]
    g = []
    for k, q in z.groupby("part"):
        mv, pv = q.y1 - q.x, q.p_y1 - q.p_x
        g.append({"part": k, "week_move_pct": mv.abs().mean() * 100, "now_guess_err_pct": (np.exp(q.p_x - q.x) - 1).abs().mean() * 100, "last_err_pct": (np.exp(q["last"] - q.x) - 1).abs().mean() * 100, "next_err_pct": (np.exp(q.p_y1 - q.y1) - 1).abs().mean() * 100, "next_last_err_pct": (np.exp(q["last"] - q.y1) - 1).abs().mean() * 100, "move_corr": float(np.corrcoef(mv.dropna(), pv[mv.notna()])[0, 1]), "direction_pct": float((np.sign(mv) == np.sign(pv))[mv.abs() > 0.005].mean() * 100), "cost_of_holding_pct": float((hold(Shop(), np.exp(q.x)) / np.exp(q.x)).mean() * 100)})
    pd.DataFrame(g).to_csv(OUT / "purchase13_gap.csv", index=False)
    print(pd.DataFrame(g).round(2).to_string())


if __name__ == "__main__":
    main()
