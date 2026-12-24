"""R6-ONION: 공급 계산과 가격 움직임이 어긋날 때(onion_conflict), 전환 시점·재고·정책 보조 시험, 2022년 4월 사례.

    python scripts/research/r6/onion6.py --data-dir data --r4 <4차 결과> --out out/r6   # 약 1분. long6.py 다음

주 후보는 onion_conflict 하나이고 식과 사전값은 노트에 점수를 보기 전에 적었다. 모든 해에 같은 식을 쓴다.
기준 달은 11월(12월 초 예측)과 12·1·2월(1~3월 갱신), 3월(보조)이다. 배울 때는 정답이 전년 11월까지 나온 줄만 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import judge6 as J  # noqa: E402
from long6 import SIMPLE, Formula, deviations, load, pull, summary, switch_dates  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402
from farmprice.model.panel import build_panel, load_raw  # noqa: E402
from farmprice.model.weekly import daily_wholesale  # noqa: E402

THETA, START, UNIT, CARRY = (0.25, 0.5, 1.0, 2.0, 4.0, np.inf), 1.0, 0.3, fc.CARRY["onion"]
CUTS, UPDATES, FRESH = (11, 12, 1, 2, 3), (12, 1, 2), 4
# (알 수 있게 된 날, 시장에서 뺀 톤). events.csv의 그해 햇양파 수매·격리. 날짜가 달까지만 적힌 것은 그달 말일로 본다
POLICY = (("2021-05-24", 10000), ("2024-07-30", 5000), ("2025-05-26", 30000), ("2026-05-31", 48000), ("2026-06-04", 30000))


def table(d: pd.DataFrame, price: pd.Series, stock: pd.Series, cuts=CUTS) -> pd.DataFrame:
    dev = deviations(price)
    g = d[(d.series == "onion") & d.cut.dt.month.isin(cuts)].copy()
    g["year"] = np.where(g.cut.dt.month >= 11, g.cut.dt.year + 1, g.cut.dt.year)
    g = g[g.month.dt.year == g.year]
    g["dev"], g["trend"] = g["last"] - g.normal_now, g.cut.map(dev) - (g.cut - 3).map(dev)
    g["pull"] = g.supply_only - g.normal - g.dev
    g["stock"], g["new"] = g.year.map(stock), g.month.dt.month >= FRESH
    return g.dropna(subset=["trend", "oper"]).sort_values(["cut", "month"]).reset_index(drop=True)


# 주 후보 ----------------------------------------------------------------------------------------------------

def conflict(g: pd.DataFrame, theta) -> pd.Series:
    """공급이 말하는 방향과 가격이 움직인 방향이 어긋난 만큼 운영 식에서 '지금의 평년 편차가 이어진다' 쪽으로 옮긴다."""
    size = np.maximum(0, -g.pull * g.trend) / UNIT**2
    k = size / (size + theta)  # θ가 무한대면 0이라 운영 그대로
    return g.oper + np.where(g.new, k * CARRY ** (g.h - 1) * (g.normal + g.dev - g.oper), 0.0)


def past(g: pd.DataFrame, year: int, without: int | None = None) -> pd.DataFrame:
    return g[(g.month <= ym(year - 1, 11)) & (g.year != (without or 0)) & g.actual.notna()]


def choose(g: pd.DataFrame, year: int, without: int | None = None) -> float:
    p = past(g, year, without)
    p = p[p.new]
    if p.year.nunique() < 3:
        return START
    score = {t: round(float(J.ape(conflict(p, t), p.actual).mean()), 9) for t in THETA}
    best = min(score.values())
    return START if score[START] == best else next(t for t in THETA if score[t] == best)


def walk(g: pd.DataFrame, without: int | None = None) -> tuple[pd.Series, dict]:
    out, used = pd.Series(np.nan, g.index), {}
    for year, q in g.groupby("year"):
        used[year] = choose(g, year, without)
        out[q.index] = conflict(q, used[year])
    return out, used


# 보조 -------------------------------------------------------------------------------------------------------

def learned(g: pd.DataFrame, x: np.ndarray) -> pd.Series:
    """운영 오차 = b·x. b는 앞선 해로 배우고 0 쪽으로 기준 달 열 개 무게만큼 당긴다. 같은 기준 달의 줄은 합쳐 하나로 센다."""
    out, x = g.oper.copy(), np.asarray(x, float)
    for year, q in g.groupby("year"):
        i = past(g, year).index
        i = i[np.isfinite(x[i]) & (x[i] != 0)]
        if len(i):
            w = 1 / g.loc[i].groupby("cut").month.transform("size").to_numpy()
            b = pull(x[i][:, None], (g.actual - g.oper)[i].to_numpy(), 0.0, w)[0]
            out[q.index] = q.oper + b * np.nan_to_num(x[q.index])
    return out


def joint(g: pd.DataFrame) -> pd.Series:
    """저장분과 햇작물의 평균 오차를 함께 배운다(계급 1). 저장분에서 본 신호가 햇작물로 이어지는 비율까지 한꺼번에 정해진다."""
    err = (g.actual - g.oper).where(g.actual.notna())
    out = g.oper.copy()
    x = g.groupby("cut")[["dev", "trend", "pull", "stock"]].mean().fillna(0)
    for year, q in g.groupby("year"):
        p = past(g, year)
        if p.cut.nunique() < 10:
            continue
        y = err[p.index].groupby([p.cut, p.new]).mean().unstack().reindex(columns=[False, True]).fillna(0)
        a = x.loc[y.index].to_numpy()
        b = np.column_stack([pull(a, y[c].to_numpy(), np.zeros(4), np.ones(len(a))) for c in y])
        _, _, vt = np.linalg.svd(a @ b, full_matrices=False)
        fix = pd.DataFrame(x.loc[q.cut].to_numpy() @ b @ np.outer(vt[0], vt[0]), q.index)
        out[q.index] = q.oper + np.where(q.new, fix[1], fix[0])
    return out


def stock_scenario(g: pd.DataFrame) -> pd.Series:
    """12월호 재고가 1년 전보다 많은 해와 적은 해로 나눠, 같은 쪽 해들의 평균 오차를 n/(n+5)만 더한다."""
    out = g.oper.copy()
    for year, q in g.groupby("year"):
        p = past(g, year)
        p = p[(p.stock > 0) == (q.stock.iloc[0] > 0)]
        e = (p.actual - p.oper).groupby([p.year, p.new]).mean().unstack()
        n = len(e)
        if n:
            out[q.index] = q.oper + n / (n + 5) * q.new.map(e.mean()).fillna(0).to_numpy()
    return out


def switch_model(dates: dict[int, pd.Timestamp], dev_nov: pd.Series) -> pd.DataFrame:
    """햇양파 조사가 시작된 날의 예상 분포(정규). 앞선 해들만 쓴다. by_price는 전년 11월 가격이 비싼 해에 이르다는 관계를 더한 것."""
    day = pd.Series({y: t.dayofyear - pd.Timestamp(y, 4, 1).dayofyear for y, t in dates.items()}).sort_index()
    out = []
    for y in range(2014, 2027):
        p = day[day.index < y]
        mean, sd = p.mean(), max(p.std() * sqrt(1 + 1 / len(p)), 3.0)
        x = dev_nov.reindex(p.index)
        ok = x.notna()
        b = float((x[ok] - x[ok].mean()) @ (p[ok] - p[ok].mean()) / (((x[ok] - x[ok].mean()) ** 2).sum() * 1.5)) if ok.sum() >= 4 else 0.0
        out.append({"year": y, "actual_day": day.get(y, np.nan), "mean": mean, "sd": sd, "last_year_day": p.iloc[-1], "by_price": mean + b * (dev_nov.get(y, np.nan) - x.mean()) if b else mean})
    return pd.DataFrame(out).set_index("year")


def share_new(month: pd.Period, mean: float, sd: float) -> float:
    """그달 평일 가운데 햇양파가 나온 뒤일 확률의 평균. mean은 4월 1일부터 센 날수."""
    days = (pd.bdate_range(month.start_time, month.end_time.normalize()) - pd.Timestamp(month.year, 4, 1)).days
    return float(np.mean([0.5 * (1 + erf((d - mean) / sd / sqrt(2))) for d in days]))


def transition(g: pd.DataFrame, sw: pd.DataFrame, use: str) -> pd.Series:
    """4·5월은 저장분(지금 가격)과 햇양파(운영 식)를 전환일 분포로 섞는다. use가 actual_day면 뒤늦게 아는 값(진단)."""
    share = {(y, m): share_new(ym(y, m), sw[use][y], 0.5 if use == "actual_day" else sw.sd[y]) for y in g.year.unique() if y in sw.index for m in (4, 5)}
    p = np.array([share.get((y, m.month), 1.0) for y, m in zip(g.year, g.month)])
    return pd.Series(np.where(g.new, p * g.oper + (1 - p) * g["last"], g.oper), g.index)


def policy(d: pd.DataFrame, model: fc.CropModel) -> pd.DataFrame:
    """수매·격리로 뺀 물량만큼 햇양파 공급을 줄여 운영 식을 다시 계산한다. 배우는 값이 없다. 발표 뒤 기준 달(5~10월)만."""
    g = d[(d.series == "onion") & d.cut.dt.month.between(5, 10) & (d.month.dt.year == d.cut.dt.year)].dropna(subset=["actual"]).copy()
    shift = []
    for cut, m in zip(g.cut, g.month):
        off = sum(t for day, t in POLICY if day[:4] == str(cut.year) and pd.Timestamp(day) <= (cut + 1).start_time + pd.Timedelta(days=2))
        slope = model.elasticity(model.prices[model.prices.index <= cut], fc.season("onion", m.month), cut.year)
        known = model.supply.production[cut.year] if cut.month >= fc.PRODUCTION_KNOWN else np.exp(model.supply.expected_gap(cut.year) + model.supply._normal(model.supply.production, cut.year))
        shift.append(slope * np.log(1 - off / known) * (1 - CARRY ** (m - cut).n))
    return g.assign(shift=shift, policy_gap=g.oper + shift).query("shift != 0")


def add_all(g: pd.DataFrame, sw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    g = g.copy()
    g["onion_conflict"], used = walk(g)
    for t in THETA[:-1]:
        g[f"conflict_{t:g}"] = conflict(g, t)
    fade = CARRY ** (g.h - 1)
    g["trend_carry"] = learned(g, g.trend * fade)
    g["fall_carry"] = learned(g, np.minimum(g.trend, 0) * fade)
    g["fall_all_months"] = learned(g, np.minimum(g.trend, 0))
    first = g[g.cut.dt.month == 11].set_index(["year", "month"]).oper
    seen = np.array([first.get((y, c), np.nan) for y, c in zip(g.year, g.cut)])  # 12월 초에 이 기준 달을 얼마로 봤나
    g["surprise"] = learned(g, np.where(g.new, np.nan_to_num(g["last"] - seen), 0.0) * fade)
    g["old_new_joint"], g["stock_scenario"] = joint(g), stock_scenario(g)
    g["transition"], g["transition_price"] = transition(g, sw, "mean"), transition(g, sw, "by_price")
    g["mix_conflict"] = (g.onion_conflict + g.oper) / 2
    g["mix_last"] = (g["last"] + g.oper) / 2
    g["season_keep"] = np.where(g.new, g.normal + fade * g.dev, g.oper)  # 공급 계산을 아예 빼고 평년과 지금 편차만
    return g, used


# 2022년 4월 ---------------------------------------------------------------------------------------------------

def april(g: pd.DataFrame, methods: list[str], long: pd.DataFrame, day: pd.DataFrame, theta: float, series: pd.Series, year: int = 2022) -> pd.DataFrame:
    """year년 4월 예측을 달마다(갱신) 그리고 최근 7일 가격으로 매주 다시 낸 값. 끝의 실제 가격은 채점에만 쓴다."""
    goal, rows = ym(year, 4), []
    actual = float(np.exp(series[goal]))
    add = lambda when, stage, m, v: rows.append({"known_until": when, "stage": stage, "method": m, "price": float(np.exp(v)), "actual": actual, "error_pct": (float(np.exp(v)) / actual - 1) * 100})  # noqa: E731
    one = long[(long["item"] == "onion") & (long.goal == str(goal))].iloc[0]
    for m in long.columns[long.columns.get_loc("oper"):]:
        add(f"{year - 1}-11", "12월 초(구조 비교)", m, one[m])
    for r in g[(g.month == goal)].to_dict("records"):
        for m in ("oper", *SIMPLE, "supply_only", *methods):
            add(str(r["cut"]), "12월 초" if r["cut"].month == 11 else "월 갱신", m, r[m])
    supply = g[(g.month == goal) & (g.cut.dt.month == 11)].supply_only.iloc[0]
    normal, dev = {m: fc._normal_price(series[series.index < min(m, ym(year - 1, 12))], m) for m in pd.period_range(ym(year - 1, 12), goal, freq="M")}, deviations(series)
    city = day.assign(city=day.key.str[-4:]).groupby(["date", "city"]).p.mean().unstack()
    for on in pd.date_range(f"{year - 1}-12-08", f"{year}-03-31", freq="7D"):
        seen = city[(city.index <= on) & (city.index > on - pd.Timedelta(days=7))]
        now, month = float(seen.mean().mean()), on.to_period("M")
        h, here = (goal - month).n, now - normal[month]
        oper = supply + CARRY**h * (now - by_supply_now(g, month))
        q = pd.DataFrame({"oper": [oper], "normal": normal[goal], "dev": here, "trend": here - dev[month - 3], "pull": supply - normal[goal] - here, "h": h + 1, "new": True})
        for m, v in (("oper", oper), ("onion_conflict", conflict(q, theta)[0]), ("conflict_1", conflict(q, START)[0]), ("last", now)):
            add(str(on.date()), "매주(최근 7일)", m, v)
    return pd.DataFrame(rows)


def by_supply_now(g: pd.DataFrame, month: pd.Period) -> float:
    """기준 달 자체의 공급 계산값. 12월 초 예측 표에 있는 달은 그 값, 12월은 운영 식을 거꾸로 풀어 구한다."""
    q = g[(g.cut == ym(month.year, month.month) - ((month.month - 11) % 12)) & (g.month == month)]
    if len(q):
        return float(q.supply_only.iloc[0])
    r = g[(g.cut == month) & g.new].iloc[0]
    return float(r["last"] - (r.oper - r.supply_only) / CARRY**r.h)


# 실행 -------------------------------------------------------------------------------------------------------

def robustness(g: pd.DataFrame, scopes: dict) -> pd.DataFrame:
    """해를 하나씩 빼고 θ를 정했을 때의 값과 점수. 2022년을 채점에서도 뺀 줄을 함께 적는다."""
    out = []
    for name, without in [("전체", None), *((f"{y}년 빼고 배움", y) for y in range(2014, 2027))]:
        f, used = walk(g, without)
        for scope, on in scopes.items():
            q = g[on & g.year.ge(2017) & g.actual.notna()]
            for sub, k in (("전체", q.year > 0), ("2022년 채점 제외", q.year != 2022)):
                out.append({"theta_from": name, "scope": scope, "scored": sub, "oper": J.ape(q.oper[k], q.actual[k]).mean(), "conflict": J.ape(f[q.index][k], q.actual[k]).mean(),
                            "thetas": " ".join(f"{y}:{t:g}" for y, t in used.items() if y >= 2017)})
    return pd.DataFrame(out)


def elasticity_by_phase(model: fc.CropModel) -> pd.DataFrame:
    """구간별 탄력성. 전 기간과, 한 해씩 뺐을 때의 폭."""
    out = []
    for phase, words in (("next", "저장기 1~3월"), ("early", "수확 초 4~6월"), ("main", "저장·출하기 7~12월")):
        year_of = lambda m, phase=phase: m.year - (phase == "next")  # noqa: E731
        p = model.prices
        each = {y: model.elasticity(p[[year_of(m) != y for m in p.index]], phase, 9999) for y in range(2013, 2027)}
        out.append({"phase": words, "elasticity": model.elasticity(p, phase, 9999), "min_leave_one_out": min(each.values()), "max_leave_one_out": max(each.values()), "most_influential_year": max(each, key=lambda y: abs(each[y] - model.elasticity(p, phase, 9999)))})
    return pd.DataFrame(out)


def leak_check(d: pd.DataFrame, price: pd.Series, stock: pd.Series, sw_dates: dict) -> list[str]:
    rng, said = np.random.default_rng(6), []
    for cut in map(pd.Period, ("2018-01", "2021-11", "2022-02", "2025-11")):
        e = d.copy()
        late = e.month > cut
        e.loc[late, "actual"] = e.actual[late] + rng.normal(0, 1, late.sum())
        for c in ("oper", "last", "normal", "supply_only", "normal_now"):
            e.loc[e.cut > cut, c] = e[c][e.cut > cut] + rng.normal()
        bad = price.where(price.index <= cut, price + rng.normal(0, 1, len(price)))
        a, b = (add_all(table(x, p, stock), switch_model({y: t for y, t in sw_dates.items() if t.to_period("M") <= cut} if i else sw_dates, november(p)))[0]
                for i, (x, p) in enumerate(((d, price), (e, bad))))
        a, b = a[a.cut == cut], b[b.cut == cut]
        num = [c for c in a.select_dtypes("number") if c not in ("actual")]
        said.append(f"기준 달 {cut}: {len(num)}열, 최대 차이 {np.nanmax(np.abs(a[num].to_numpy() - b[num].to_numpy())):.1e}")
    return said


def november(price: pd.Series) -> pd.Series:
    dev = deviations(price)
    dev = dev[dev.index.month == 11]  # 12월 초에도 아는 전년 11월 편차를 쓴다
    return pd.Series(dev.to_numpy(), dev.index.year + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    d, series = load(args.r4)
    price, krei = series["onion"], pd.read_csv(args.data_dir / "events/krei_december_2010_2026.csv")
    stock = np.log1p(krei[krei["item"] == "onion"].set_index("target_year").stock_yoy_pct / 100)
    dates = switch_dates(args.data_dir)["onion"]
    sw = switch_model(dates, november(price))
    g, used = add_all(table(d, price, stock), sw)
    methods = list(g.columns[g.columns.get_loc("onion_conflict"):])
    long = pd.read_csv(args.out / "long_predictions.csv")
    panel = build_panel(args.data_dir, weather=False)
    f = Formula(args.data_dir, "onion", panel, {})

    p = g[g.year >= 2017].assign(item="onion", month_=lambda t: t.cut.astype(str), goal=lambda t: t.month.astype(str), known_at=lambda t: [str((m + 1).start_time.date() + pd.Timedelta(days=2)) for m in t.month])
    p = p.drop(columns=["month", "series", "cut", "december", "normal_now"]).rename(columns={"month_": "month"})
    p[["item", "month", "goal", "known_at", "h", "actual", "oper", *SIMPLE, "supply_only", "dev", "trend", "pull", "stock", *methods]].to_csv(args.out / "onion_predictions.csv", index=False)
    cut = p.month.str[5:].astype(int)
    targets = {"12월 초 연간": cut == 11, "1~3월 갱신": cut.isin(UPDATES), "4월 초 갱신(보조)": cut == 3}
    parts = []
    for name, on in targets.items():
        main_ = ("onion_conflict",) if "보조" not in name else ()
        parts.append(J.judge(p[on], methods, "oper", SIMPLE, main_, J.CROPS, lag=11, bundle="ONION", item="onion", target=name).merge(summary(p[on], methods).drop(columns="item"), on="method"))
    whole = pd.concat([pd.read_csv(args.out / "judge_long.csv"), *parts], ignore_index=True)
    whole = J.correct_many(whole.assign(dm_p=whole.dm_p.fillna(1.0)))  # 판정 기간 예측이 운영과 똑같으면 검정값이 없다
    whole.to_csv(args.out / "judge_G.csv", index=False)

    g_all = {"12월 초 연간": g.cut.dt.month.eq(11), "1~3월 갱신": g.cut.dt.month.isin(UPDATES)}
    robustness(g, g_all).round(3).to_csv(args.out / "onion_robustness.csv", index=False)
    day = daily_wholesale(load_raw(args.data_dir, "region_price", "onion"), "onion")
    april(g, methods, long, day, used[2022], price).round(2).to_csv(args.out / "onion_2022_04.csv", index=False)
    sw.assign(diagnostic_actual=[J.ape(q, a).mean() if len(a) else np.nan for q, a in ((transition(k, sw, "actual_day")[k.actual.notna()], k.actual.dropna()) for k in (g[(g.year == y) & (g.month.dt.month == 4)] for y in sw.index))]).round(2).to_csv(args.out / "onion_switch.csv")
    elasticity_by_phase(f.model).round(3).to_csv(args.out / "onion_elasticity.csv", index=False)
    pol = policy(d, f.model)
    pol = pol.assign(oper_ape=J.ape(pol.oper, pol.actual), policy_ape=J.ape(pol.policy_gap, pol.actual), year=pol.cut.dt.year)
    pol.groupby("year")[["shift", "oper_ape", "policy_ape"]].mean().join(pol.groupby("year").size().rename("n")).round(3).to_csv(args.out / "onion_policy.csv")
    e = g[g.year.ge(2014) & g.cut.dt.month.eq(11) & g.actual.notna()]
    e = e.assign(side=np.where(e.stock > 0, "재고 과잉(전년보다 많음)", "재고 부족(전년보다 적음)"), move=e.actual - e["last"], error=e.actual - e.oper)
    e.groupby(["side", "new"]).agg(years=("year", "nunique"), move_mean=("move", "mean"), move_p10=("move", lambda v: v.quantile(0.1)), move_p90=("move", lambda v: v.quantile(0.9)), error_mean=("error", "mean")).round(3).to_csv(args.out / "onion_stock_scenarios.csv")
    print("해마다 고른 θ", {int(k): v for k, v in used.items()})
    print("\n".join(leak_check(d, price, stock, dates)))


if __name__ == "__main__":
    main()
