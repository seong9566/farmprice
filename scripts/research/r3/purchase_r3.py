"""R3-BUY: 거래자료 입력 틀과 검증기, 합성 자료, 제약을 넣은 구매 모의실험, 민감도 분석.

    python scripts/research/r3/purchase_r3.py --out data/processed/research-r3 --docs docs/research/round3/business

실제 사업자의 거래자료는 없다. 가격만 실제 시장 통계(일별 도매가)이고 사업자의 수요·창고·비용·제약은 가상 값이다.
"예측의 가치"는 예측을 쓰는 전략이 재고 기준 전략(ss)과 가격만 보는 전략(ma)을 모두 1% 이상, 5년 중 4년 이상 이길 때만 인정한다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {"order_date": "주문일(YYYY-MM-DD)", "delivery_date": "입고일(YYYY-MM-DD)", "commodity": "품목(onion, garlic, apple, pear, pork, beef)",
           "product_spec": "규격·등급(자유 입력)", "quantity_kg": "입고량(kg)", "unit_price_won_per_kg": "매입 단가(원/kg, 부가세 제외)",
           "supplier_code": "거래처 구분 코드(이름 대신 임의의 코드)", "delivery_fee_won": "배송·주문 비용(원)", "waste_kg": "폐기·감모량(kg, 없으면 0)",
           "used_or_sold_kg": "그 입고분 가운데 쓰거나 판 양(kg, 모르면 빈칸)", "note": "비고"}
REQUIRED = ("order_date", "delivery_date", "commodity", "quantity_kg", "unit_price_won_per_kg")
COMMODITIES = ("onion", "garlic", "apple", "pear", "pork", "beef")
PRIVATE = ("supplier_name", "business_number", "phone", "email", "address", "account")  # 받지 않는 칸


def validate(d: pd.DataFrame) -> list[str]:
    """거래자료의 문제를 사람이 읽을 문장으로 돌려준다. 비어 있으면 통과다."""
    problems = [f"필수 칸이 없습니다: {c}" for c in REQUIRED if c not in d.columns]
    problems += [f"개인정보·사업자 정보 칸은 넣지 않습니다: {c}" for c in d.columns if c.lower() in PRIVATE]
    if problems:
        return problems
    order, arrive = (pd.to_datetime(d[c], errors="coerce") for c in ("order_date", "delivery_date"))
    qty, price = (pd.to_numeric(d[c], errors="coerce") for c in ("quantity_kg", "unit_price_won_per_kg"))
    for name, bad in (("날짜를 읽을 수 없습니다", order.isna() | arrive.isna()), ("입고일이 주문일보다 앞섭니다", arrive < order),
                      ("입고량이 0 이하이거나 숫자가 아닙니다", ~(qty > 0)), ("단가가 0 이하이거나 숫자가 아닙니다", ~(price > 0)),
                      ("모르는 품목입니다", ~d.commodity.isin(COMMODITIES)),
                      ("같은 주문이 두 번 있습니다", d.duplicated(["order_date", "delivery_date", "commodity", "quantity_kg", "unit_price_won_per_kg",
                                                         *(c for c in ("supplier_code", "product_spec") if c in d.columns)]))):
        if bad.any():
            problems.append(f"{name}: {int(bad.sum())}줄 (첫 줄 {int(np.flatnonzero(bad.to_numpy())[0]) + 2})")
    if "waste_kg" in d.columns:
        waste = pd.to_numeric(d.waste_kg, errors="coerce").fillna(0)
        if (waste > qty).any():
            problems.append(f"폐기량이 입고량보다 많습니다: {int((waste > qty).sum())}줄")
    for item, g in d.assign(p=price).groupby("commodity"):
        odd = (g.p > g.p.median() * 5) | (g.p < g.p.median() / 5)
        if odd.any():
            problems.append(f"{item}: 단가가 중앙값의 5배를 넘거나 1/5에 못 미치는 줄 {int(odd.sum())}개(단위 확인)")
    return problems


@dataclass(frozen=True)
class Business:
    name: str
    daily_kg: float
    room_days: int  # 창고에 넣을 수 있는 양(며칠치)
    delivery: float  # 주문 한 번의 배송·주문 비용(원)
    storage: float  # 원/kg/월
    lead_days: int = 1  # 주문에서 입고까지
    min_order_days: float = 1.0  # 최소 주문량(며칠치)
    unit_kg: float = 20.0  # 주문 단위(상자)
    discount: tuple = ((7, 0.01), (21, 0.02))  # (며칠치 이상, 할인율)
    monthly_loss: float = 0.03  # 한 달 감모율(품질 저하)
    shelf_days: int = 90  # 이보다 오래된 재고는 버린다
    disposal: float = 100.0  # 폐기 비용(원/kg)
    shortage: float = 1.3  # 품절이면 그날 가격의 이 배수로 급히 산다
    demand_noise: float = 0.1
    order_weekdays: tuple = (0, 1, 2, 3, 4)  # 주문할 수 있는 요일


BUSINESS = (Business("작은 식당", 10, 10, 5_000, 30), Business("식자재 유통", 300, 30, 60_000, 10), Business("저장고 도매상", 2_000, 60, 200_000, 10))
INTEREST, SAFETY = 0.05, 2
STRATEGIES = {"periodic": "정기 정량(매주 한 주치)", "ss": "재고 기준(s, S)", "season": "계절만", "ma": "30일 이동평균과 견줌",
              "oper": "운영 모델의 다음 달 예측", "mix50": "새 후보(운영과 일별 모델 반반)", "agree": "확률 선별(두 모델이 같은 쪽일 때만)",
              "perfect": "다음 달 평균을 미리 아는 경우(상한)"}
USES_FORECAST = ("oper", "mix50", "agree")


def demand(days: pd.DatetimeIndex, b: Business, seed: int) -> np.ndarray:
    week = np.array([1.0, 1.0, 1.0, 1.05, 1.2, 1.05, 0.7])
    noise = np.random.default_rng(seed).uniform(1 - b.demand_noise, 1 + b.demand_noise, len(days))
    return b.daily_kg * week[days.dayofweek] * noise


def simulate(days: pd.DatetimeIndex, price: np.ndarray, need: np.ndarray, expect: np.ndarray, strategy: str, b: Business,
             know_demand: bool = True) -> dict:
    """하루씩 주문·입고·사용·감모·폐기를 따라가 든 돈을 센다. expect는 그날 본 다음 달 가격의 예상 변화(로그), 없으면 0."""
    carry = (b.storage + price.mean() * (INTEREST / 12 + b.monthly_loss)) / price.mean()  # 한 달 들고 있는 비용(가격 대비)
    lots: list[list[float]] = [[b.daily_kg * (SAFETY + 3), 0.0]]  # [양, 나이]
    coming: list[tuple[int, float]] = []
    cost = dict.fromkeys(("purchase", "delivery", "storage", "finance", "shortage", "disposal"), 0.0)
    orders = wasted = short_kg = 0
    low, base_top = b.lead_days + SAFETY, b.lead_days + SAFETY + 7
    for t, day in enumerate(days):
        gap = (days[t] - days[t - 1]).days if t else 1
        arrived = sum(q for when, q in coming if when <= t)
        coming = [(when, q) for when, q in coming if when > t]
        if arrived:
            lots.append([arrived, 0.0])
        for lot in lots:  # 감모와 나이
            lot[0] *= (1 - b.monthly_loss) ** (gap / 30)
            lot[1] += gap
        old = sum(q for q, age in lots if age > b.shelf_days)
        if old:
            wasted += old
            cost["disposal"] += old * b.disposal
            lots = [lot for lot in lots if lot[1] <= b.shelf_days]
        want = need[t]
        while want > 1e-9 and lots:  # 먼저 들어온 것부터 쓴다
            take = min(want, lots[0][0])
            lots[0][0] -= take
            want -= take
            if lots[0][0] <= 1e-9:
                lots.pop(0)
        if want > 1e-9:
            short_kg += want
            cost["shortage"] += want * price[t] * b.shortage
        on_hand = sum(q for q, _ in lots)
        cost["storage"] += on_hand * b.storage * gap / 30
        cost["finance"] += on_hand * price[t] * INTEREST * gap / 365
        usual = need[max(0, t - 20):t + 1].mean() if not know_demand else b.daily_kg
        position = on_hand + sum(q for _, q in coming)
        top = base_top
        if strategy == "periodic":
            buy = usual * 7 if t % 5 == 0 else 0.0
        else:
            signal = expect[t] if np.isfinite(expect[t]) else 0.0
            if strategy != "ss":
                top = b.room_days if signal > carry else low + 2 if signal < -carry else base_top
            buy = max(0.0, top * usual - position) if position < low * usual or (top == b.room_days and position < 0.8 * top * usual) else 0.0
        if buy > 0 and day.dayofweek in b.order_weekdays:
            buy = max(buy, b.min_order_days * b.daily_kg)
            buy = np.ceil(buy / b.unit_kg) * b.unit_kg
            buy = min(buy, max(0.0, b.room_days * b.daily_kg * 1.2 - position))
            if buy > 0:
                rate = max([r for d, r in b.discount if buy >= d * b.daily_kg], default=0.0)
                cost["purchase"] += buy * price[t] * (1 - rate)
                cost["delivery"] += b.delivery
                coming.append((t + b.lead_days, buy))
                orders += 1
    left = sum(q for q, _ in lots) + sum(q for _, q in coming)
    total = sum(cost.values()) - left * price[-1]
    return {**cost, "left_value": left * price[-1], "total": total, "orders": orders, "wasted_kg": wasted, "short_kg": short_kg,
            "used_kg": float(need.sum()), "won_per_kg": total / need.sum()}


def signals(g: pd.DataFrame, noise: float = 0.0, seed: int = 0) -> dict[str, np.ndarray]:
    now, rng = g.now.to_numpy(), np.random.default_rng(seed)
    blur = rng.normal(0, noise, len(g)) if noise else 0.0
    oper, mix, blend = (g[c].to_numpy() - now + blur for c in ("oper", "mix50", "blend"))
    ma = np.log(np.exp(g.now).rolling(30, min_periods=10).mean()).to_numpy()
    agree = np.where((oper > 0) == (blend > 0), np.where(np.abs(oper) < np.abs(blend), oper, blend), 0.0)
    zero = np.zeros(len(g))
    return {"periodic": zero, "ss": zero, "season": g.season.to_numpy() - now, "ma": ma - now, "oper": oper, "mix50": mix, "agree": agree,
            "perfect": g.actual.to_numpy() - now}


def run(p: pd.DataFrame, businesses=BUSINESS, noise: float = 0.0, know_demand: bool = True, years=range(2022, 2027)) -> pd.DataFrame:
    rows = []
    for item, g in p.groupby("item", sort=False):
        for year in years:
            y = g[g.date.dt.year == year].sort_values("date")
            y = y[y.oper.notna() & y.actual.notna()]
            if len(y) < 150:
                continue
            days, price, sig = pd.DatetimeIndex(y.date), np.exp(y.now.to_numpy()), signals(y, noise, year)
            for b in businesses:
                need = demand(days, b, year)
                for s in STRATEGIES:
                    rows.append({"item": item, "business": b.name, "year": year, "strategy": s, **simulate(days, price, need, sig[s], s, b, know_demand)})
    return pd.DataFrame(rows)


def value(r: pd.DataFrame) -> pd.DataFrame:
    """전략마다 정기 정량 대비 절감률, 그리고 예측을 쓰는 전략이 ss와 ma를 모두 이긴 해의 수."""
    wide = r.pivot_table(index=["item", "business", "year"], columns="strategy", values="total")
    rows = []
    for (item, business), g in wide.groupby(level=["item", "business"]):
        for s in STRATEGIES:
            row = {"item": item, "business": business, "strategy": s, "saving_vs_periodic_pct": (1 - g[s].sum() / g.periodic.sum()) * 100,
                   "saving_vs_ss_pct": (1 - g[s].sum() / g.ss.sum()) * 100, "saving_vs_ma_pct": (1 - g[s].sum() / g.ma.sum()) * 100,
                   "years": len(g), "years_beat_both": int(((g[s] < g.ss) & (g[s] < g.ma)).sum())}
            row["forecast_value"] = bool(s in USES_FORECAST and row["saving_vs_ss_pct"] >= 1 and row["saving_vs_ma_pct"] >= 1
                                         and row["years_beat_both"] >= np.ceil(len(g) * 0.8))
            rows.append(row)
    return pd.DataFrame(rows)


def synthetic(p: pd.DataFrame, b: Business, item: str, year: int, seed: int = 0) -> pd.DataFrame:
    """실제 도매가를 따라 만든 가상의 거래자료(매주 주문, 단가에 ±3% 흔들림). 틀과 검증기를 시험하는 데 쓴다."""
    g = p[(p["item"] == item) & (p.date.dt.year == year)].sort_values("date").drop_duplicates("date")
    rng, rows = np.random.default_rng(seed), []
    for d, now in zip(g.date[::5], g.now[::5]):
        qty = np.ceil(b.daily_kg * 7 * rng.uniform(0.8, 1.2) / b.unit_kg) * b.unit_kg
        rows.append({"order_date": d.date().isoformat(), "delivery_date": (d + pd.Timedelta(days=b.lead_days)).date().isoformat(), "commodity": item,
                     "product_spec": "상품", "quantity_kg": qty, "unit_price_won_per_kg": round(float(np.exp(now)) * rng.uniform(0.97, 1.03)),
                     "supplier_code": f"S{rng.integers(1, 4)}", "delivery_fee_won": b.delivery, "waste_kg": round(qty * rng.uniform(0, 0.03), 1),
                     "used_or_sold_kg": "", "note": "합성 자료"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    p = pd.read_parquet(args.out / "monthly_mix.parquet")
    p = p[(p.target == "next_calendar_month") & p.shown]
    args.docs.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame([COLUMNS], index=["설명"]).T.rename_axis("column").reset_index()
    template["required"] = template.column.isin(REQUIRED)
    template.to_csv(args.docs / "transactions_columns.csv", index=False)
    pd.DataFrame(columns=list(COLUMNS)).to_csv(args.docs / "transactions_template.csv", index=False)
    sample = synthetic(p, BUSINESS[1], "onion", 2026)
    sample.to_csv(args.docs / "transactions_synthetic_example.csv", index=False)
    with pd.ExcelWriter(args.docs / "transactions_template.xlsx") as book:
        pd.DataFrame(columns=list(COLUMNS)).to_excel(book, sheet_name="거래자료", index=False)
        template.to_excel(book, sheet_name="칸 설명", index=False)
        sample.to_excel(book, sheet_name="합성 예시", index=False)
    assert not validate(sample), validate(sample)
    base = run(p)
    base.round(2).to_csv(args.out / "purchase_r3_runs.csv", index=False)
    v = value(base)
    v.round(3).to_csv(args.out / "purchase_r3_value.csv", index=False)
    wholesaler = BUSINESS[2]
    cases = {"기본": {}, "보관비 절반": {"storage": wholesaler.storage / 2}, "보관비 두 배": {"storage": wholesaler.storage * 2},
             "감모율 절반": {"monthly_loss": 0.015}, "감모율 두 배": {"monthly_loss": 0.06}, "매입량 절반": {"daily_kg": wholesaler.daily_kg / 2},
             "매입량 두 배": {"daily_kg": wholesaler.daily_kg * 2}, "수요 변동 ±30%": {"demand_noise": 0.3}, "창고 30일치": {"room_days": 30},
             "창고 90일치": {"room_days": 90}, "배송 당일": {"lead_days": 0}, "배송 5일": {"lead_days": 5}, "할인 없음": {"discount": ()},
             "최소 주문 3일치": {"min_order_days": 3.0}}
    rows = []
    for name, change in cases.items():
        rows.append(value(run(p, (replace(wholesaler, **change),))).assign(case=name))
    for sigma in (0.05, 0.10, 0.20):
        rows.append(value(run(p, (wholesaler,), noise=sigma)).assign(case=f"예측에 잡음 {int(sigma * 100)}%"))
    rows.append(value(run(p, (wholesaler,), know_demand=False)).assign(case="수요를 지난 4주 평균으로 어림"))
    s = pd.concat(rows, ignore_index=True)
    s.round(3).to_csv(args.out / "purchase_r3_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(v.pivot_table(index=["item", "business"], columns="strategy", values="saving_vs_periodic_pct").round(2).to_string())
    print(v[v.strategy.isin(USES_FORECAST)][["item", "business", "strategy", "saving_vs_ss_pct", "saving_vs_ma_pct", "years_beat_both", "forecast_value"]].round(2).to_string())
    print(s[s.strategy == "mix50"].pivot_table(index="case", columns="item", values="saving_vs_ss_pct").round(2).to_string())


if __name__ == "__main__":
    main()
