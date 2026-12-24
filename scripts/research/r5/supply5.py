"""R5-SUPPLY, R5-LEAD: 12월 초 연간 예측의 수급 구조식, 생산량 정보의 값어치, 축산 공급 선행과 원화 수입 단가.

    python scripts/research/r5/supply5.py --data-dir data --r4 <4차 결과> --out out/r5   # 약 30초

구조식은 log(가격/평년) = a·(현재 가격의 평년 편차) + b·(생산량의 평년 편차) + c·(12월호 재고의 평년 편차)이고, 구간(저장분, 햇작물 초기, 본)마다 계수가 다르다.
양파·통마늘·깐마늘의 계수는 공통 값에서 품목 차이가 나오는 계층 베이즈로 묶는다. 사전 값은 자료를 보기 전에 경제학에서 흔한 크기로 정했다.
실제 생산량이 든 조건은 그때 알 수 없는 정보라 값어치를 재는 데만 쓴다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2"), str(HERE.parents[1])]
import judge5 as J  # noqa: E402
from short_term import ridge_fit  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model.panel import build_panel  # noqa: E402

CROPS = {"onion": ("onion", "wholesale"), "bulb": ("garlic", fc.BULB), "clove": ("garlic", "wholesale")}
PHASES = ("old", "early", "main")
# (계수, 사전 평균, 공통 표준편차, 품목 차이 표준편차)
PRIOR = {"now": {"old": (0.8, 0.3, 0.15), "early": (0.3, 0.3, 0.15), "main": (0.3, 0.3, 0.15)},
         "gap": {"old": (-0.5, 0.5, 0.3), "early": (-1.0, 0.7, 0.4), "main": (-1.0, 0.7, 0.4)},
         "stock": {"old": (-0.5, 0.4, 0.2), "early": (-0.2, 0.3, 0.15), "main": (0.0, 0.2, 0.1)}}
SIGMA, SHARED = 0.25, 0.6  # 한 달 오차의 크기와, 같은 해·같은 품목·같은 구간의 오차가 함께 움직이는 비율


def table(data_dir: Path, r4: Path) -> pd.DataFrame:
    b = pd.read_parquet(r4 / "base_monthly.parquet")
    b = b[b.december & b.series.isin(list(CROPS))].assign(cut=lambda d: pd.PeriodIndex(d.cut, freq="M"), month=lambda d: pd.PeriodIndex(d.month, freq="M"))
    b = b[b.month.dt.year == b.cut.dt.year + 1].assign(year=lambda d: d.month.dt.year)
    panel, stock = build_panel(data_dir, weather=False), pd.read_csv(data_dir / "events/krei_december_2010_2026.csv")
    rows = []
    for s, (item, market) in CROPS.items():
        model, g = fc.CropModel(panel, item, market), b[b.series == s].copy()
        level = np.log1p(stock[stock["item"] == item].set_index("target_year").stock_yoy_pct / 100).sort_index().cumsum()  # 전년비를 이은 재고 지수
        dev = {y: level.get(y, np.nan) - level[(level.index < y) & (level.index >= y - 5)].mean() for y in level.index}
        g["phase"] = [("old" if fc.season(item, m.month) == "old" else fc.season(item, m.month)) for m in g.month]
        g["stock"] = g.year.map(dev).fillna(0.0)
        g["now"] = g["last"] - g.normal_now
        actual, expected = {}, {}
        for y in g.year.unique():
            for box, f in ((actual, model.supply.actual_gap), (expected, model.supply.expected_gap)):
                try:
                    box[y] = f(y)
                except (KeyError, ValueError):
                    box[y] = np.nan
        prev = {y: actual.get(y - 1, np.nan) for y in g.year.unique()}
        for y in g.year.unique():  # 저장분은 전년산 생산량(12월 초에는 이미 발표)
            if not np.isfinite(prev[y]):
                try:
                    prev[y] = model.supply.actual_gap(y - 1)
                except (KeyError, ValueError):
                    prev[y] = 0.0
        old = g.phase == "old"
        g["gap_expected"] = np.where(old, g.year.map(prev), g.year.map(expected))
        g["gap_actual"] = np.where(old, g.year.map(prev), g.year.map(actual))
        perfect = {}
        for y, cut in g.drop_duplicates("year").set_index("year").cut.items():
            if np.isfinite(actual[y]):
                p = model.predict(y, cut, gap=actual[y])
                perfect |= dict(zip(p.month, fc.keep_near(p, p.log_price, p.log_current.iloc[0])))
        g["oper_actual"] = g.month.map(perfect)
        rows.append(g)
    d = pd.concat(rows, ignore_index=True)
    return d.dropna(subset=["normal", "now", "gap_expected"])


def design(d: pd.DataFrame, gap: str, use_stock: bool, shape: str = "linear") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """열: (변수 × 구간)의 공통 계수와 품목 차이. 사전 평균과 분산을 함께 돌려준다."""
    cols, mean, var = [], [], []
    for name in ("now", "gap", *(["stock"] if use_stock else [])):
        x = d[gap if name == "gap" else name].to_numpy(float)
        x = np.nan_to_num(x)
        for phase in PHASES:
            on = (d.phase == phase).to_numpy()
            m, sd, dev = PRIOR[name][phase]
            forms = [(x, m, sd)]
            if name == "gap" and shape == "asymmetric":  # 부족(음수)과 과잉(양수)의 기울기 차이
                forms.append((np.minimum(x, 0), 0.0, 0.5))
            if name == "gap" and shape == "threshold":  # 평년에서 7% 넘게 벗어난 만큼만 더 크게 반응
                forms.append((np.sign(x) * np.maximum(np.abs(x) - 0.07, 0), 0.0, 0.7))
            if name == "gap" and shape == "quadratic":
                forms.append((x**2 * 5, 0.0, 0.5))
            for v, pm, ps in forms:
                cols.append(v * on)
                mean.append(pm)
                var.append(ps**2)
            for s in CROPS:
                cols.append(x * on * (d.series == s).to_numpy())
                mean.append(0.0)
                var.append(dev**2)
    return np.column_stack(cols), np.array(mean), np.array(var)


def fit(x, y, mean, var, group, weight=None, rounds: int = 0) -> np.ndarray:
    """사후 평균. 같은 묶음(품목·해·구간)의 오차는 SHARED만큼 상관이 있다고 보고 무게를 준다. rounds>0이면 중앙값 회귀(반복 가중)."""
    w = np.ones(len(y)) if weight is None else weight
    beta = mean
    for _ in range(rounds + 1):
        a, b = np.diag(1 / var), mean / var
        for g in np.unique(group):
            i = group == g
            n = i.sum()
            inv = np.linalg.inv((1 - SHARED) * np.eye(n) + SHARED)
            r = np.sqrt(w[i])
            v = (r[:, None] * inv * r) / SIGMA**2
            a = a + x[i].T @ v @ x[i]
            b = b + x[i].T @ v @ y[i]
        beta = np.linalg.solve(a, b)
        if rounds:
            w = np.minimum(SIGMA / np.maximum(np.abs(y - x @ beta), 0.02), 5)
    return beta


def walk(d: pd.DataFrame, train_gap: str, test_gap: str, use_stock: bool, shape: str = "linear", fade: float = 1.0, median: bool = False, draws=None) -> np.ndarray:
    """해마다 전년 11월까지의 정답으로만 배운다."""
    out, y = np.full(len(d), np.nan), (d.actual - d.normal).to_numpy()
    group = (d.series + d.year.astype(str) + d.phase).to_numpy()
    for year in range(2014, d.year.max() + 1):
        end = pd.Period(year=year - 1, month=11, freq="M")
        know, test = ((d.month <= end) & np.isfinite(y) & d[train_gap].notna()).to_numpy(), (d.year == year).to_numpy()
        if know.sum() < 12 or not test.any():
            continue
        x, mean, var = design(d, train_gap, use_stock, shape)
        beta = fit(x[know], y[know], mean, var, group[know], fade ** (year - d.year[know].to_numpy()), rounds=15 if median else 0)
        if draws is None:
            z = design(d, test_gap, use_stock, shape)[0][test]
            out[test] = d.normal[test] + z @ beta
        else:  # 예상 생산량의 분포(앞선 해들의 실제 − 예상)에 대해 예측 중앙값을 구한다
            miss = (d.gap_actual - d.gap_expected)[know & (d.phase != "old").to_numpy()].groupby([d.series, d.year]).first().dropna().to_numpy()
            p = [design(d.assign(shifted=d.gap_expected + e * (d.phase != "old")), "shifted", use_stock, shape)[0][test] @ beta for e in miss]
            out[test] = d.normal[test] + np.median(p, axis=0)
    return out


def coefficients(d: pd.DataFrame) -> pd.DataFrame:
    """모든 해로 배운 계수(설명용). 생산량이 10% 줄 때와 늘 때의 가격 변화도 적는다."""
    y, know = (d.actual - d.normal).to_numpy(), (d.actual.notna() & d.gap_actual.notna()).to_numpy()
    group, rows = (d.series + d.year.astype(str) + d.phase).to_numpy(), []
    x, mean, var = design(d, "gap_actual", True, "asymmetric")
    beta = fit(x[know], y[know], mean, var, group[know])
    for s in CROPS:
        for phase in PHASES:
            if phase == "early" and s != "onion":
                continue
            one = lambda g: design(pd.DataFrame({"series": [s], "phase": [phase], "now": [0.0], "stock": [0.0], "gap_actual": [g]}), "gap_actual", True, "asymmetric")[0] @ beta  # noqa: E731, B023
            q = d[(d.series == s) & (d.phase == phase)]
            rows.append({"series": s, "phase": phase, "years": q[q.actual.notna()].year.nunique(), "price_change_when_10pct_less": (np.exp(one(np.log(0.9))[0]) - 1) * 100,
                         "price_change_when_10pct_more": (np.exp(one(np.log(1.1))[0]) - 1) * 100})
    return pd.DataFrame(rows)


def crop_part(args) -> None:
    d = table(args.data_dir, args.r4)
    d["struct_nostock"] = walk(d, "gap_actual", "gap_expected", False)
    d["struct"] = walk(d, "gap_actual", "gap_expected", True)
    d["struct_actual"] = walk(d, "gap_actual", "gap_actual", False)
    d["struct_stock_actual"] = walk(d, "gap_actual", "gap_actual", True)
    d["struct_dist"] = walk(d, "gap_actual", "gap_expected", True, "asymmetric", draws=True)
    for shape in ("asymmetric", "threshold", "quadratic"):
        d[f"struct_{shape}"] = walk(d, "gap_actual", "gap_expected", True, shape)
    d["struct_varying"] = walk(d, "gap_actual", "gap_expected", True, fade=0.85)
    d["struct_median"] = walk(d, "gap_actual", "gap_expected", True, median=True)
    d["struct_mix"] = (d.oper + d.struct) / 2
    d.assign(cut=d.cut.astype(str), goal=d.month.astype(str), month=d.cut.astype(str)).to_parquet(args.out / "supply.parquet", index=False)
    coefficients(d).round(2).to_csv(args.out / "supply_coefficients.csv", index=False)


# 축산 -------------------------------------------------------------------------------------------------------

def monthly(path: Path, item: str, factor: str) -> pd.Series:
    t = pd.read_csv(path)
    t = t[(t["item"] == item) & (t.factor == factor)]
    return pd.Series(t.value.to_numpy(float), pd.PeriodIndex(t.month, freq="M")).sort_index()


def leads(args) -> tuple[pd.DataFrame, dict]:
    """사육·출생이 몇 달 뒤의 도축을 설명하는가(전년 대비끼리의 상관). 목표 가격은 쓰지 않는다."""
    import compare_herd as H

    kill = pd.read_csv(args.data_dir / "raw/kmta/slaughter.csv")
    kill.index = pd.PeriodIndex(kill.month, freq="M")
    yoy = {i: (lambda s: s - s.shift(12))(np.log(kill[c].rolling(3).mean())) for i, c in (("pork", "pork"), ("beef", "hanwoo"))}
    herd = H.read_herd(next((args.data_dir / "raw/herd_age/pork").glob("*.xlsx")))
    births, calves = H.read_births(args.data_dir / "raw/herd_age/beef"), H.read_calves(args.data_dir / "raw/kosis_cattle_age/beef")
    rows = []
    for age in herd:
        for lag in range(0, 13):
            x = pd.concat([herd[age].rename("x"), yoy["pork"].rename("y").pipe(lambda s: s.set_axis(s.index - lag))], axis=1).dropna()
            rows.append({"item": "pork", "indicator": age, "lag_months": lag, "n": len(x), "corr": x.x.corr(x.y)})
    for name, s in (("male_births", births.steer), ("males_under_1", calves)):
        for lag in range(12, 40, 2):
            x = pd.concat([s.rename("x"), yoy["beef"].rename("y").pipe(lambda v: v.set_axis(v.index - lag))], axis=1).dropna()
            rows.append({"item": "beef", "indicator": name, "lag_months": lag, "n": len(x), "corr": x.x.corr(x.y)})
    return pd.DataFrame(rows), {"herd": herd, "births": births, "calves": calves, "kill": yoy}


def livestock_part(args) -> None:
    table_, box = leads(args)
    table_.round(3).to_csv(args.out / "lead_lags.csv", index=False)
    f = args.data_dir / "factors/import.csv"
    fx = monthly(f, "all", "원/달러 환율(월평균)")
    b = pd.read_parquet(args.r4 / "base_monthly.parquet")
    b = b[b.series.isin(["pork", "beef"]) & b.h.between(1, 7)].assign(cut=lambda d: pd.PeriodIndex(d.cut, freq="M"), month=lambda d: pd.PeriodIndex(d.month, freq="M"))
    parts, passes = [], []
    for item, g in b.groupby("series"):
        g = g.reset_index(drop=True)
        price = g.drop_duplicates("cut").set_index("cut")["last"]
        # 관세청 수입액은 CIF라 운임·보험이 이미 들어 있다. 다시 더하지 않는다. 통계는 다음 달 중순에 나와 한 달 늦게 쓴다
        cost = np.log(monthly(f, item, "수입단가(전체)") * fx).rolling(3).mean()
        rel = (price - cost).dropna()
        rel = rel - rel.rolling(36, min_periods=24).mean()
        change = cost - cost.shift(12)
        for lag in range(13):
            y = (price - price.shift(12)).dropna()
            x = pd.concat([y.rename("y"), change.shift(lag).rename("x")], axis=1).dropna()
            passes.append({"item": item, "lag_months": lag, "n": len(x), "corr_all": x.y.corr(x.x), "corr_to_2016": x.y[x.index <= "2016-12"].corr(x.x[x.index <= "2016-12"]),
                           "corr_2017_on": x.y[x.index >= "2017-01"].corr(x.x[x.index >= "2017-01"])})
        y, fix, picked = (g.actual - g.oper).to_numpy(), np.full(len(g), np.nan), {}
        if item == "pork":
            t = {(m, a): v for a in box["herd"] for m, v in box["herd"][a].items()}
            ready = lambda cut, m: (lambda s: t.get((s, "m4_6" if (m - s).n < 2 else "m2_4" if (m - s).n < 4 else "under2" if (m - s).n < 6 else "sow"), np.nan))((cut - 1) - (cut - 1).month % 3)  # noqa: E731
        else:
            ready = lambda cut, m: box["calves"].get(m - 24, np.nan)  # noqa: E731  (1세 미만 수소는 약 24달 뒤 30개월령)
        supply = np.array([ready(c, m) for c, m in zip(g.cut, g.month)])
        kill = np.array([box["kill"][item].get(c - 1, np.nan) for c in g.cut])
        feats = {lag: np.column_stack([[rel.get(c - 1 - lag, np.nan) for c in g.cut], [change.get(c - 1 - lag, np.nan) for c in g.cut], supply, kill]) for lag in range(0, 13, 3)}
        for year in range(2014, g.cut.dt.year.max() + 2):
            end = pd.Period(year=year - 1, month=11, freq="M")
            know, test = ((g.month <= end) & np.isfinite(y)).to_numpy(), (np.where(g.cut.dt.month >= 11, g.cut.dt.year + 1, g.cut.dt.year) == year)
            if know.sum() < 100 or not test.any():
                continue
            half = know & (g.month <= end - 24).to_numpy()  # 시차는 배우는 구간의 마지막 두 해로만 고른다
            check = know & ~half
            score = {lag: np.abs(y[check] - ridge_fit(x[half], y[half])(x[check])).mean() if half.sum() > 60 else 0 for lag, x in feats.items()}
            lag = min(score, key=score.get)
            picked[year] = lag
            fix[test] = ridge_fit(feats[lag][know], y[know])(feats[lag][test])
        g["ls_supply"], g["ls_supply_half"] = g.oper + fix, g.oper + 0.5 * fix
        g["lag_used"] = np.where(g.cut.dt.month >= 11, g.cut.dt.year + 1, g.cut.dt.year)
        g["lag_used"] = g.lag_used.map(picked)
        parts.append(g)
    pd.DataFrame(passes).round(3).to_csv(args.out / "import_lags.csv", index=False)
    d = pd.concat(parts, ignore_index=True)
    d.assign(goal=d.month.astype(str), month=d.cut.astype(str)).drop(columns="cut").to_parquet(args.out / "lead.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    crop_part(args)
    livestock_part(args)


if __name__ == "__main__":
    main()
