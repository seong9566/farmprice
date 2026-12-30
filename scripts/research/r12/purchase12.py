"""구매 판단 모의(가상 계산). 하루 필요량이 있는 구매자가 날마다 '오늘 며칠 치까지 채울까'를 정한다. 도매가격으로 한 계산이며 실제 매입 절감액이 아니다.

    python scripts/research/r12/purchase12.py     # purchase12.csv(업종 × 품목), purchase12_year.csv, purchase12_sens.csv, purchase12_today.csv

견줌: 예측을 쓰지 않는 방법 (날마다, 주 1회, 2주 1회, 한 달 치, 지난 30일 평균보다 쌀 때 더 사기 두 가지, 30일 평균으로 돌아간다고 보고 사기) 가운데 고르는 기간(2017~2021)에서 가장 싼 것.
예측을 쓰는 방법: 앞으로 7·14·30일의 예측 오름폭이 보관·감모·자금 비용을 넘으면 그날까지의 필요량을 앞당겨 산다. 얼마나 확신할 때 움직일지(문턱)는 고르는 기간에서 정한다.
비용: 배송비(한 번), 보관비, 감모, 자금 이자, 유통기한 넘긴 것의 폐기, 결품은 없도록 산다(다 떨어지면 그날 산다). 창고 한도를 넘지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from common12 import KO, OUT, boot, holm


@dataclass(frozen=True)
class Buyer:
    name: str
    need: float        # kg/일
    cap: int           # 창고에 둘 수 있는 날수
    life: dict         # 품목별 유통기한(일)
    keep: float        # 보관비(원/kg/일)
    drop: float        # 배송비(원/회)
    waste: float       # 하루 감모율
    rate: float = 0.06 # 자금 비용(연)


L = {"onion": 60, "clove": 45, "apple": 60, "pear": 60, "beef": 21, "pork": 14}
BUYERS = [
    Buyer("정육점", 30, 14, {"beef": 21, "pork": 10}, 3.0, 20000, 0.001),
    Buyer("식당", 10, 7, {"onion": 21, "clove": 21, "beef": 7, "pork": 7}, 5.0, 8000, 0.002),
    Buyer("식자재업체", 500, 30, L, 1.5, 60000, 0.0012),
    Buyer("유통업체", 5000, 45, L, 0.8, 250000, 0.0010),
    Buyer("소매점", 60, 14, {k: min(v, 21) for k, v in L.items()}, 3.0, 25000, 0.0020),
]


def cost_ahead(b: Buyer, p: float, d: np.ndarray) -> np.ndarray:
    """d일 뒤에 쓸 1kg을 오늘 살 때 더 드는 값(원/kg)."""
    return p * ((1 - b.waste) ** -d - 1) + b.keep * d + p * b.rate / 365 * d


def simulate(px: np.ndarray, want: np.ndarray, b: Buyer, days: np.ndarray, life: int) -> dict:
    """want[t]: t일에 채워 둘 목표 날수(0이면 떨어졌을 때만 하루 치). px는 날마다의 가격(쉬는 날은 앞 값, 그날은 못 산다)."""
    lots, tot, deliv, keep, waste, bought, fin = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    top = min(b.cap, life)
    for t in range(len(px)):
        lots = [(q * (1 - b.waste), a) for q, a in lots]
        old = sum(q for q, a in lots if t - a >= life)
        waste += old
        lots = [(q, a) for q, a in lots if t - a < life]
        have = sum(q for q, _ in lots)
        goal = min(max(want[t], 0), top) * b.need
        nxt = 1
        while t + nxt < len(px) and not days[t + nxt]:
            nxt += 1
        if days[t]:
            least = nxt * b.need                                    # 다음 장날까지는 반드시 있어야 한다
            q = max(0.0, max(goal, least) - have) if have < max(goal * (0.999 if goal > least else 1), least) and (goal > have + 0.5 * b.need or have < least) else 0.0
            if q > 0:
                tot += q * px[t]
                deliv += b.drop
                bought += q
                fin += q * px[t]
                lots.append((q, t))
        use = b.need
        left = []
        for q, a in lots:
            k = min(q, use)
            use -= k
            if q - k > 1e-9:
                left.append((q - k, a))
        lots = left
        if use > 1e-6:                                              # 결품: 소매로 급히 사서 메운다(도매가의 1.3배)
            tot += use * px[t] * 1.3
        have = sum(q for q, _ in lots)
        keep += have * b.keep + have * px[t] * b.rate / 365
    tot -= sum(q for q, _ in lots) * px[-1]                         # 끝에 남은 것은 그날 값으로 되돌려 셈
    return {"cost": (tot + deliv + keep) / (len(px) * b.need), "waste_pct": waste / max(bought, 1) * 100, "orders": deliv / b.drop}


def table(k: str) -> pd.DataFrame:
    """날짜별 가격과 그날 아는 예측. 예측은 표본 밖(해마다 1월 1일에 배운 10차와 path12)."""
    p = pd.read_parquet(OUT / "path12.parquet", columns=["key", "date", "target", "now", "path12", "a10"])
    p = p[p.key == k]
    w = p.pivot_table(index="date", columns="target", values="path12")[["d7", "d14", "d30"]]
    now = p.drop_duplicates("date").set_index("date").now.sort_index()
    full = pd.date_range("2017-01-01", "2026-12-28")
    d = pd.DataFrame({"x": now.reindex(full).ffill(limit=60)})
    d["open"] = now.reindex(full).notna().to_numpy() & (full.dayofweek < 6)
    for c in w:
        d[c] = w[c].reindex(full)
    # 살지 말지는 아침에 정한다: 그때 아는 것은 앞 장날까지의 값과 예측이고, 사는 값은 그날의 값이다(1차 독립 검증에서 고침)
    d["seen"] = d.x.shift(1)
    d["ma30"] = d.x.rolling(30, min_periods=10).mean().shift(1)
    for c in w:
        d[c] = d[c].ffill(limit=10).shift(1)
    for h in (7, 14, 30):
        d[f"back{h}"] = (d.ma30 - d.seen) * min(1.0, h / 14)                       # 모델 없는 규칙: 두 주에 걸쳐 30일 평균으로 돌아간다
    truth = d.x
    for h in (7, 14, 30):
        d[f"true{h}"] = truth.shift(-h) - truth
    return d.dropna(subset=["x"])


def plans(d: pd.DataFrame, b: Buyer, life: int) -> dict[str, np.ndarray]:
    n, top = len(d), min(b.cap, life)
    t = np.arange(n)
    out = {"날마다": np.zeros(n)}
    for nm, g in (("주 1회", 7), ("2주 1회", 14), ("한 달 치", 30)):
        if g <= top:
            out[nm] = np.where(t % g == 0, g, 0)
            out[nm + "(다 쓰면)"] = "refill", g
    for c in (0.02, 0.05):
        out[f"30일 평균보다 {int(c * 100)}% 쌀 때 채우기"] = np.where(d.seen < d.ma30 - c, top, min(7, top))
    out["30일 평균으로 돌아간다고 보고 사기"] = "back", 1
    return out


def refill(g: int, d, b, life, extra=None):
    """재고가 떨어질 때 g일 치를 사고, extra(날마다의 목표 날수)가 더 크면 그만큼 채운다."""
    want = np.zeros(len(d))
    left = 0
    for i, o in enumerate(d.open.to_numpy()):
        e = 0 if extra is None else extra[i]
        if o and (left <= 1 or e > left + 2):
            want[i] = max(g if left <= 1 else 0, e)
            left = max(left, want[i])
        left = max(0, left - 1)
    return want


def ahead(d: pd.DataFrame, b: Buyer, life: int, th: float, kind: str = "d") -> np.ndarray:
    """예측 오름폭 × (1 - th)가 앞당겨 사는 비용보다 크면 채울 날수."""
    P, top = np.exp((d.x if kind == "true" else d.seen.fillna(d.x)).to_numpy()), min(b.cap, life)
    f = d[[f"{kind}7", f"{kind}14", f"{kind}30"]].fillna(0).to_numpy()
    days = np.arange(1, top + 1)
    F = np.array([np.interp(days, [0, 7, 14, 30], [0, *r]) for r in f])
    gain = P[:, None] * np.expm1(F * (1 - th)) - np.array([cost_ahead(b, p, days) for p in P])
    good = gain > 0.002 * P[:, None]
    return np.where(good.any(axis=1), top - np.argmax(good[:, ::-1], axis=1), 0)


def use_plan(w, d, b, life):
    if not isinstance(w, tuple):
        return w
    return refill(1, d, b, life, ahead(d, b, life, 0.0, "back")) if w[0] == "back" else refill(w[1], d, b, life)


def year_costs(d, want, b, life):
    r = []
    for y, g in d.groupby(d.index.year):
        i = d.index.year == y
        r.append({"year": y, **simulate(np.exp(g.x.to_numpy()), want[i], b, g.open.to_numpy(), life)})
    return pd.DataFrame(r).set_index("year")


def month_costs(d, want, b, life):
    """달마다의 비용(블록 부트스트랩용). 해 전체를 돌린 뒤 산 값을 쓴 달에 나누지 않고, 석 달 단위로 끊어 돌린다."""
    q = d.index.to_period("Q")
    return pd.Series({str(k): simulate(np.exp(d.x[q == k].to_numpy()), want[q == k], b, d.open[q == k].to_numpy(), life)["cost"] for k in q.unique()})


def main() -> None:
    rows, years, sens, today = [], [], [], []
    for b in BUYERS:
        for k, life in b.life.items():
            d = table(k)
            dev = d.index.year <= 2021
            P = {n: use_plan(w, d, b, life) for n, w in plans(d, b, life).items()}
            C = {n: year_costs(d, w, b, life) for n, w in P.items()}
            base = min(C, key=lambda n: C[n].cost[C[n].index <= 2021].mean())
            g = {"날마다": 1}.get(base, 0)
            step = next((int(v) for s, v in (("주 1회", 7), ("2주", 14), ("한 달", 30)) if base.startswith(s)), 1 if "돌아간다" in base else 7 if "평균" in base else 1)
            step = min(step, b.cap, life)
            best, pick = 1e18, None
            for th in (0.0, 0.25, 0.5, 0.75):
                for m in sorted({1, step, min(7, b.cap, life)}):
                    w = refill(m, d, b, life, ahead(d, b, life, th))
                    c = year_costs(d[dev], w[dev], b, life).cost.mean()
                    if c < best:
                        best, pick = c, (th, m)
            use = best < 0.999 * C[base].cost[C[base].index <= 2021].mean()        # 고르는 기간에 0.1%도 못 이기면 예측을 쓰지 않는다
            wf = refill(pick[1], d, b, life, ahead(d, b, life, pick[0]))
            wp = refill(pick[1], d, b, life, ahead(d, b, life, 0.0, "true"))
            f, o = year_costs(d, wf, b, life), year_costs(d, wp, b, life)
            bk = C["30일 평균으로 돌아간다고 보고 사기"]
            h = f.index >= 2022
            a, z = C[base].cost[h].mean(), f.cost[h].mean()
            head = d[~dev]
            mb, mf = month_costs(head, P[base][~dev], b, life), month_costs(head, wf[~dev], b, life)
            lo, hi, p = boot(mb.index, (mf / mb - 1) * 100)
            rows.append({"buyer": b.name, "item": KO[k], "need_kg_day": b.need, "cap_days": min(b.cap, life), "best_simple": base, "dev_simple": C[base].cost[~h].mean(), "dev_forecast": f.cost[~h].mean(), "use_forecast": use, "rule": f"문턱 {pick[0]}, 기본 {pick[1]}일 치", "simple_won_kg": a, "forecast_won_kg": z, "saving_pct": (1 - z / a) * 100, "saving_low": -hi, "saving_high": -lo, "p": p, "years_won": f"{int((f.cost[h] < C[base].cost[h]).sum())}/{int(h.sum())}", "back_rule_saving_pct": (1 - bk.cost[h].mean() / a) * 100, "quarter_saving_pct": (1 - mf.mean() / mb.mean()) * 100, "perfect_saving_pct": (1 - o.cost[h].mean() / a) * 100, "daily_buy_cost": C["날마다"].cost[h].mean(), "waste_pct": f.waste_pct[h].mean(), "orders_year": f.orders[h].mean(), "saving_won_month": (a - z) * b.need * 30})
            years += [{"buyer": b.name, "item": KO[k], "year": y, "simple": C[base].cost[y], "forecast": f.cost[y]} for y in f.index]
            t = d.dropna(subset=["d7"]).iloc[-1]
            pr = float(np.exp(t.seen))
            n = int(ahead(d.loc[[t.name]], b, life, pick[0])[0])
            today.append({"buyer": b.name, "item": KO[k], "date": str(t.name.date()), "price": round(pr), "move7_pct": np.expm1(t.d7) * 100, "move14_pct": np.expm1(t.d14) * 100, "move30_pct": np.expm1(t.d30) * 100, "stock_days": max(n, pick[1] if use else step) if use else step, "advice": (f"{n}일 치까지 미리" if n > step else "평소대로") if use else "평소대로(예측의 이득이 확인되지 않음)", "expected_saving_won_kg": round(max(0.0, pr * np.expm1(np.interp(max(n, 1), [0, 7, 14, 30], [0, t.d7, t.d14, t.d30])) - cost_ahead(b, pr, np.array([max(n, 1)]))[0]), 1) if use and n > step else 0.0})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    r.loc[r.use_forecast, "p_holm"] = holm(r.p[r.use_forecast])
    r["proven"] = r.use_forecast & (r.saving_low > 0) & (r.saving_pct > 0) & (r.p_holm < 0.1)
    r.to_csv(OUT / "purchase12.csv", index=False)
    pd.DataFrame(years).to_csv(OUT / "purchase12_year.csv", index=False)
    pd.DataFrame(today).to_csv(OUT / "purchase12_today.csv", index=False)
    from dataclasses import replace

    for b in BUYERS[2:4]:                                                            # 비용 가정이 바뀔 때
        for k in ("onion", "pork"):
            d = table(k)
            row = r[(r.buyer == b.name) & (r["item"] == KO[k])].iloc[0]
            th, m = float(row.rule.split()[1].strip(",")), int(row.rule.split()[3].replace("일", ""))
            for nm, q in {"기본": b, "보관비 두 배": replace(b, keep=b.keep * 2), "감모 두 배": replace(b, waste=b.waste * 2), "배송비 절반": replace(b, drop=b.drop / 2), "이자 10%": replace(b, rate=0.10), "창고 절반": replace(b, cap=b.cap // 2)}.items():
                life = b.life[k]
                h = d.index.year >= 2022
                P = {n: use_plan(w, d, q, life) for n, w in plans(d, q, life).items()}
                C = {n: year_costs(d, w, q, life).cost for n, w in P.items()}
                bs = min(C, key=lambda n: C[n][C[n].index <= 2021].mean())
                f = year_costs(d, refill(min(m, q.cap), d, q, life, ahead(d, q, life, th)), q, life).cost
                sens.append({"buyer": b.name, "item": KO[k], "case": nm, "best_simple": bs, "saving_pct": (1 - f[f.index >= 2022].mean() / C[bs][C[bs].index >= 2022].mean()) * 100})
    pd.DataFrame(sens).to_csv(OUT / "purchase12_sens.csv", index=False)
    print(r.drop(columns=["dev_simple", "dev_forecast", "need_kg_day"]).round(2).to_string())
    print(pd.DataFrame(sens).pivot_table(index=["buyer", "item"], columns="case", values="saving_pct").round(2).to_string())


if __name__ == "__main__":
    main()
