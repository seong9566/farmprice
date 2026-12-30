"""11차 경제적 가치. **모두 가상 계산이며 실거래가 아니다.** 월평균 도매가(경락가)에 그대로 사고팔 수 있다고 가정한다.

    python scripts/research/r11/econ11.py      # econ11.csv(한 달 앞 매입), econ11_farm.csv(양파 저장 판매), econ11_when.csv(정육점 1주/2주/한 달)

1. 한 달 앞 매입(정육점 부위별, 음식점·소매점의 돼지와 양파): 말일(부위는 말일이 든 주의 평균값)에 다음 달 치의 0·50·100%를 미리 살지 정한다.
   비용 = 금융 + 보관 + 감모(품질 하락). 재고 한도는 한 달 치. 최소 주문량은 한 달 치의 절반.
2. 양파 농가의 저장 판매: 7월 말부터 다음 해 3월 말까지 달마다 팔지 더 둘지 정한다. 저장비, 감모, 금융, 입출고비를 뺀다.
비교: 그때그때(현재 가격 유지), 늘 절반 미리(정기 구매), 계절, R10(A), R11(D), 가상시장(sim), 정답을 아는 경우.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r7")]
import data11 as D
from score7 import block_ci

W = D.W / "r11"
COST = {"부위": {"낮음": 0.015, "보통": 0.04, "높음": 0.08}, "돼지": {"낮음": 0.015, "보통": 0.04, "높음": 0.08}, "양파": {"낮음": 0.02, "보통": 0.05, "높음": 0.10}}
WHY = {"부위": "금융 0.4 + 냉동 보관 0.6 + 냉동에 따른 값 하락 3%(가정)", "돼지": "금융 0.4 + 냉동 보관 0.6 + 값 하락 3%(가정)", "양파": "금융 0.4 + 보관 1.0 + 부패·감모 3.6%(가정)"}


def policies(g: pd.DataFrame, cols: dict, cost: float) -> dict:
    """g: goal, pay(지금 내는 로그 값), ref(지금 아는 로그 값), actual, 예측 열. 절감률(%) = 다음 달 치를 다음 달 값에 살 때보다 얼마나 덜 냈나."""
    gain = 1 - np.exp(g.pay - g.actual).to_numpy() * (1 + cost)
    out = {"그때그때": np.zeros(len(g)), "늘 절반 미리": 0.5 * gain, "정답을 안다면": np.where(gain > 0, gain, 0)}
    for n, c in cols.items():
        e = 1 - np.exp(g.ref - g[c]).to_numpy() * (1 + cost)
        out[n] = np.where(e > 0.02, 1.0, np.where(e > 0, 0.5, 0.0)) * gain  # 기대 이득 2% 넘으면 전부, 0~2%면 절반
    return out


def table(user, item, kind, g, cols) -> list[dict]:
    rows = []
    for lv, c in COST[kind].items():
        p = policies(g, cols, c)
        plain = max(("그때그때", "늘 절반 미리", "계절"), key=lambda n: p[n].mean())
        for n, v in p.items():
            d = (v - p[plain]) * 100
            lo, hi = block_ci(g.goal.astype(str).to_numpy(), d) if n != plain and np.any(d) else (0.0, 0.0)
            rows.append({"user": user, "item": item, "cost_level": lv, "cost_pct": c * 100, "cost_note": WHY[kind], "policy": n, "months": g.goal.nunique(), "n": len(g), "save_pct": v.mean() * 100, "worst_month_pct": v.min() * 100, "acted_pct": np.mean(v != 0) * 100, "best_plain": plain, "extra_pp": d.mean(), "ci_low": lo, "ci_high": hi})
    return rows


def buy_ahead() -> pd.DataFrame:
    rows = []
    s = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/data/processed/research-r10/results/parts.csv", dtype={"grade": str})
    s = s[(s.species == "pork") & (s.freq == "W")].drop_duplicates(["part", "start"], keep="last")
    wk = np.log(s.assign(d=pd.to_datetime(s.start)).pivot(index="d", columns="part", values="won"))
    c = pd.read_parquet(W / "cut_head_pred.parquet")
    c = c[(c.view == "말일") & c.actual.notna() & (c.goal.astype(str) >= "2024-01")].copy()
    mon = c.date - pd.to_timedelta(c.date.dt.day_of_week, unit="D")
    c["pay"] = [wk[p].get(d, np.nan) for p, d in zip(c.part, mon)]
    c = c.dropna(subset=["pay"]).assign(ref=lambda x: x["last"])
    c["season_p"], c["cut11"] = c.season, (c.ecm + c.st_stock) / 2
    five = c[c.part.isin(["삼겹살", "목심", "앞다리", "뒷다리", "등심"])]
    cols = {"계절": "season_p", "R10": "c10", "R11 후보(cut11)": "cut11"}
    for p, g in five.groupby("part"):
        rows += table("정육점", p, "부위", g.sort_values("goal"), cols)
    rows += table("정육점", "다섯 부위 평균", "부위", five.sort_values("goal"), cols)
    for item, ko, kind in (("pork", "돼지(경락가)", "돼지"), ("onion", "양파", "양파")):
        h = pd.read_parquet(W / f"head_{item}.parquet")
        h = h[(h.k == 1) & (h.on != 22) & h.actual.notna() & (h.goal.astype(str) >= "2022-01")].sort_values("goal").assign(pay=lambda x: x.now, ref=lambda x: x.now)
        rows += table("음식점·소매점", ko, kind, h, {"계절": "base", "R10": "A", "R11(D)": "D", "R11(F)": "F", "가상시장만": "sim"})
    return pd.DataFrame(rows)


def farm() -> tuple[pd.DataFrame, pd.DataFrame]:
    """양파 농가. 7월 말에 가진 물량 1을 9달 동안 판다. 값은 그달 말 가격(now), 팔지 않은 몫은 3월에 모두 판다."""
    h = pd.read_parquet(W / "head_onion.parquet")
    h = h[h.on != 22].copy()
    h["m"] = pd.PeriodIndex(h.origin, freq="M")
    price = h.drop_duplicates("m").set_index("m").now
    months = [7, 8, 9, 10, 11, 12, 1, 2, 3]
    norm_share = np.array([0.04, 0.07, 0.10, 0.13, 0.16, 0.15, 0.14, 0.12, 0.09])
    rows = []
    for lv, (won, shrink) in {"낮음": (1.2, 0.010), "보통": (10.0, 0.020), "높음": (13.0, 0.035)}.items():
        for y in range(2013, 2026):
            ms = [pd.Period(f"{y if m >= 7 else y + 1}-{m:02d}", "M") for m in months]
            ok = h[h.m.isin(ms[:-1])].groupby("m")[["base", "A", "D", "sim"]].apply(lambda q: bool(q.notna().all().all() and len(q) == 3))
            if not all(m in price.index for m in ms) or not ok.reindex(ms[:-1], fill_value=False).all():  # 예측이 없는 연산은 모든 방법에서 뺀다
                continue
            keep = ((1 - shrink) * (1 - 0.004)) ** np.arange(9)
            net = np.exp(price[ms].to_numpy()) * keep - won * np.arange(9) - np.where(np.arange(9) > 0, 11.0, 0)
            r = {"일찍 판매(7월 모두)": net[0], "평년 달력대로": float(net @ norm_share), "늦게 판매(3월 모두)": net[-1], "고르게": net.mean(), "정답을 안다면": net.max()}
            for n, c in {"계절": "base", "R10": "A", "R11(D)": "D", "가상시장만": "sim"}.items():
                sold = None
                for i, m in enumerate(ms):
                    if i == 8:
                        sold = i
                        break
                    q = h[(h.m == m)].set_index("k")[c]
                    if q.isna().any() or not {1.0, 3.0, 6.0} <= set(q.index):
                        continue
                    now = np.exp(price[m])
                    ahead = np.interp(np.arange(1, 9 - i), [1, 3, 6], np.exp(q.loc[[1.0, 3.0, 6.0]].to_numpy()))
                    value = ahead * ((1 - shrink) * 0.996) ** np.arange(1, 9 - i) - won * np.arange(1, 9 - i) - (11.0 if i == 0 else 0)
                    if value.max() <= now:
                        sold = i
                        break
                r[n] = net[sold]
            rows += [{"cost_level": lv, "crop": y, "policy": k, "won_per_kg": v, "period": "개발 ~2020" if y < 2021 else "대표 2021~2025"} for k, v in r.items()]
    t = pd.DataFrame(rows)
    base = t[t.policy == "평년 달력대로"].set_index(["cost_level", "crop"]).won_per_kg
    t["vs_calendar_pct"] = (t.won_per_kg / base.loc[list(zip(t.cost_level, t.crop))].to_numpy() - 1) * 100
    s = t.groupby(["cost_level", "period", "policy"]).agg(crops=("crop", "nunique"), won_per_kg=("won_per_kg", "mean"), vs_calendar_pct=("vs_calendar_pct", "mean"), worst_crop_pct=("vs_calendar_pct", "min"), crops_won=("vs_calendar_pct", lambda x: int((x > 0).sum()))).reset_index()
    fixed = t[t.policy.isin(["일찍 판매(7월 모두)", "평년 달력대로", "늦게 판매(3월 모두)", "고르게", "계절"])].groupby(["cost_level", "period", "policy"]).won_per_kg.mean()
    best = fixed.groupby(["cost_level", "period"]).agg(["idxmax", "max"])  # 예측을 쓰지 않는 방법 가운데 가장 나은 것(정답을 본 뒤 고름)
    s["best_plain"] = [best["idxmax"][(r.cost_level, r.period)][2] for r in s.itertuples()]
    s["vs_best_plain_pct"] = [(r.won_per_kg / best["max"][(r.cost_level, r.period)] - 1) * 100 for r in s.itertuples()]
    return t, s


def when() -> pd.DataFrame:
    """정육점이 삼겹살을 지금/1주 뒤/한 달 뒤 사는 값의 차이가 얼마나 되는지(예측 없이 본 여지)."""
    s = pd.read_csv("/mnt/project-files/data/processed/research-r10/results/parts.csv", dtype={"grade": str})
    s = s[(s.species == "pork") & (s.freq == "W")].drop_duplicates(["part", "start"], keep="last")
    wk = s.assign(d=pd.to_datetime(s.start)).pivot(index="d", columns="part", values="won").loc["2024-01-01":]
    return pd.DataFrame([{"part": p, "wait": f"{k}주", "mean_abs_change_pct": wk[p].pct_change(k).abs().mean() * 100, "up_over_4pct_share": (wk[p].pct_change(k) > 0.04).mean() * 100} for p in ("삼겹살", "목심", "앞다리", "뒷다리", "등심") for k in (1, 2, 4)])


if __name__ == "__main__":
    b = buy_ahead()
    b.to_csv(W / "econ11.csv", index=False)
    print(b[b.cost_level == "보통"].drop(columns=["cost_note", "cost_level"]).round(2).to_string())
    t, s = farm()
    t.to_csv(W / "econ11_farm_crop.csv", index=False)
    s.to_csv(W / "econ11_farm.csv", index=False)
    print(s.round(1).to_string())
    w = when()
    w.to_csv(W / "econ11_when.csv", index=False)
    print(w.round(1).to_string())
