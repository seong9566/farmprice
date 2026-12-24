"""R3-FROST: 사과 개화기 냉해 지수와 수확량의 관계를 다시 따져 보고, 문턱을 넘은 해에만 생산을 줄여 잡는 규칙을 채점한다.

    python scripts/research/r3/frost_r3.py --data-dir data --out data/processed/research-r3

지수는 2차 덧붙임 6의 orchard_bloom(산지 관측소, 실제 만개일에 맞춘 개화기, 한계 온도보다 2도 높은 선 아래의 도·일)이다.
계획은 RESEARCH_PLAN_R3.md. 2차 결과를 본 뒤 세운 규칙이라 기준을 채워도 최고 SHADOW다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parents[1]))
import common  # noqa: E402
import frost_hourly as W  # noqa: E402
import frost_orchard as F  # noqa: E402

from farmprice.model import fruit as fr  # noqa: E402
from farmprice.model.forecast import ym  # noqa: E402
from farmprice.model.panel import load_raw, yearly_supply  # noqa: E402

ITEM, FIRST = "apple", 2019
LEVELS = ("정상", "경미", "중간", "심각")


class StepFrost(F.ShortFrost):
    """지수가 그때까지의 해들의 상위 1/3 문턱을 넘은 해에만, 그때까지 문턱을 넘은 해들의 평균 감소율만큼 줄인다."""

    def level(self, year: int) -> tuple[int, float]:
        x, y = self.x.loc[:year - 1].align(self.y.loc[:year - 1], join="inner")
        ok, now = x.notna() & y.notna(), self.x.get(year, np.nan)
        if not np.isfinite(now) or ok.sum() < F.LEARN_YEARS:
            return 0, 0.0
        x, y = x[ok], y[ok]
        mild, moderate = x.quantile(2 / 3), x.quantile(5 / 6)
        if now <= mild:
            return 0, 0.0
        stage = 3 if now >= x.max() else 2 if now > moderate else 1
        same = y[x > (moderate if stage >= 2 else mild)]
        if len(same) < 2:  # 그 단계의 지난 해가 둘 못 되면 경미 이상인 해 전체로 구한다
            same = y[x > mild]
        return stage, min(0.0, float(same.mean())) if len(same) else 0.0

    def effect(self, year: int) -> float:
        return self.level(year)[1]


def relation(x: pd.Series, y: pd.Series) -> dict:
    """지수 변화와 수확량 변화(로그)의 상관과 그 튼튼함."""
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    r = d.x.corr(d.y)
    loo = {int(k): d.drop(k).x.corr(d.drop(k).y) for k in d.index}
    rng = np.random.default_rng(0)
    boot = [d.iloc[rng.integers(len(d), size=len(d))].pipe(lambda s: s.x.corr(s.y)) for _ in range(5000)]
    without = d.drop([2020, 2023], errors="ignore")
    n = len(d)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return {"years": n, "first": int(d.index.min()), "last": int(d.index.max()), "pearson": r, "spearman": d.x.corr(d.y, method="spearman"),
            "t_stat": t, "boot_low95": float(np.nanquantile(boot, 0.025)), "boot_high95": float(np.nanquantile(boot, 0.975)),
            "loo_min": min(loo.values()), "loo_max": max(loo.values()), "loo_weakest_when_dropping": max(loo, key=loo.get),
            "without_2020_2023": without.x.corr(without.y), "years_without": len(without)}, loo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weather = F.load(args.data_dir / "raw/agri_weather_fruit", ITEM)
    bloom = F.observed_bloom(args.data_dir / "raw/apple_growth")
    fitted = F.table(weather, ITEM, F.warmth_at_bloom(weather, bloom))
    prices, supply = fr.load_prices(args.data_dir, ITEM), fr.load_supply(args.data_dir, ITEM)
    raw = load_raw(args.data_dir, "kosis_area", ITEM)
    stat = yearly_supply(raw[raw.TBL_ID == "DT_1ET0292"])
    yields = stat.production_t / stat.area_ha
    models = {"frost_linear": F.ShortFrost(prices, supply, ITEM, pd.Series(dtype=float), yields),
              "frost_step": StepFrost(prices, supply, ITEM, pd.Series(dtype=float), yields)}
    for m in models.values():
        m.x = F.change(fitted, "margin")
    x, y = models["frost_step"].x, models["frost_step"].y
    summary, loo = relation(x, y)
    coverage = fitted.groupby("year").agg(stations=("station", "nunique"), areas=("area", "nunique"))
    # 생산 예측: 5월 초에 본 그해 10a당 수확량 변화(앞선 5년 대비)
    rows = []
    for year in range(FIRST, int(y.dropna().index.max()) + 1):
        stage, cut = models["frost_step"].level(year)
        rows.append({"year": year, "index_change": x.get(year), "stage": LEVELS[stage], "actual_pct": (np.exp(y[year]) - 1) * 100,
                     "five_year_mean_pct": 0.0, "frost_linear_pct": (np.exp(models["frost_linear"].effect(year)) - 1) * 100,
                     "frost_step_pct": (np.exp(cut) - 1) * 100})
    prod = pd.DataFrame(rows)
    for c in ("five_year_mean", "frost_linear", "frost_step"):
        prod[c + "_abs_err"] = (prod[c + "_pct"] - prod.actual_pct).abs()
    stage_2026 = models["frost_step"].level(2026)
    # 가격 예측: 4·5월 가격까지 아는 예측의 햇사과 달
    plain, method, out = fr.Fruit(prices, supply, ITEM), fr.METHOD[ITEM], []
    for year in range(FIRST, common.CONFIRM[1] + 1):
        for month in W.FROST_CUTS:
            p = plain.predict(year, ym(year, month), (method,))
            out.append(p.assign(base=p[method], **{n: m.predict(year, ym(year, month), (method,))[method] for n, m in models.items()}))
    df = pd.concat(out, ignore_index=True)
    df = df[~df.stored].dropna(subset=["actual"])
    err = pd.DataFrame({c: common.ape(df[c], df.actual) for c in ("base", *models)}).groupby(df.year.to_numpy()).mean().rename_axis("year")
    err["stage"] = [LEVELS[models["frost_step"].level(v)[0]] for v in err.index]
    hit = err[err.stage != "정상"]
    quiet_same = bool(np.allclose(err.base[err.stage == "정상"], err.frost_step[err.stage == "정상"]))
    better = int((hit.frost_step < hit.base).sum())
    gain = float(err.base.mean() - err.frost_step.mean())
    meets = bool(len(hit) and better >= np.ceil(len(hit) * 2 / 3) and gain >= 0.3 and quiet_same)
    result = {**summary, "flagged_years": [int(v) for v in hit.index], "flagged_better": better, "mean_gain_pp": gain,
              "mean_gain_linear_pp": float(err.base.mean() - err.frost_linear.mean()), "quiet_years_unchanged": quiet_same,
              "meets_preset_rule": meets, "decision": "SHADOW" if meets else "REJECTED", "stage_2026": LEVELS[stage_2026[0]],
              "effect_2026_pct": (np.exp(stage_2026[1]) - 1) * 100,
              "production_mae_pp": {c: float(prod[c + "_abs_err"].mean()) for c in ("five_year_mean", "frost_linear", "frost_step")}}
    pd.Series(result).to_json(args.out / "frost_r3_summary.json", force_ascii=False, indent=1)
    pd.DataFrame({"x_index_change": x, "y_log_yield_change": y, "corr_without_this_year": pd.Series(loo)}).join(coverage).rename_axis("year") \
        .round(4).to_csv(args.out / "frost_r3_years.csv")
    prod.round(3).to_csv(args.out / "frost_r3_production.csv", index=False)
    err.round(3).to_csv(args.out / "frost_r3_price_errors.csv")
    print(pd.Series(result).to_string())
    print(prod.round(1).to_string())
    print(err.round(2).to_string())


if __name__ == "__main__":
    main()
