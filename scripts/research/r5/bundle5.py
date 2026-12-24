"""5차 결과를 외부 검토용 묶음으로 만든다. 이용 조건을 확인하지 못한 협회 일별 원값은 넣지 않는다.

    python scripts/research/r5/bundle5.py --out out/r5 --to <묶음을 둘 폴더>

묶음 안의 reproduction/recompute.py는 묶음의 csv만으로 주요 숫자를 다시 계산해 expected.json과 견준다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[3]
DOCS = ROOT / "docs/research/round5"
NAMES = {"judge.csv": "statistical_tests.csv", "headline.csv": "candidate_metrics.csv", "metrics.csv": "baseline_metrics.csv", "alpha_ext.csv": "correction_coefficients.csv",
         "persistence.csv": "shock_persistence.csv", "import_lags.csv": "import_cost_analysis.csv", "lead_lags.csv": "exchange_rate_analysis.csv", "direction.csv": "direction_predictions.csv",
         "ranges.csv": "calibration_metrics.csv", "fix_surges.csv": "surge_crash_predictions.csv", "purchase.csv": "purchase_simulations.csv", "latest.csv": "latest_forecast.csv",
         "defects.csv": "robustness_checks.csv", "days.csv": "asof_day_metrics.csv"}
MISSING = {"daily_predictions.csv": "1·3·7·14일 뒤 예측은 5차에서 새로 하지 않음(3·4차 묶음 참고)", "yearahead_predictions.csv": "연간 예측 줄은 supply_demand_predictions.csv에 있음",
           "asof_23_predictions.csv": "23일 기준 줄은 realtime_correction_predictions.csv에서 on=23", "remaining_month_predictions.csv": "realtime_correction_predictions.csv에서 k=0",
           "inventory_estimates.csv": "달마다 재고 자료가 없어 추정하지 않음", "seasonal_baseline_predictions.csv": "계절 기준은 각 예측 표의 normal 칸",
           "interval_predictions.csv": "범위는 집계(calibration_metrics.csv)만 있음", "large_error_cases.csv": "baseline_metrics.csv의 worst10·p95 칸과 onion_2022_04.csv",
           "feature_contributions.csv": "특징을 고르는 모델이 통과하지 않아 만들지 않음", "ablation_results.csv": "자료별 넣고 빼기는 statistical_tests.csv의 SUPPLY·LEAD 줄",
           "live_evaluations.csv": "실전 채점 0건", "data_availability.csv": "data_inventory.csv의 상태 칸", "FEATURE_REGISTRY.md": "종합 보고서 10~11절", "EXPERIMENT_REGISTRY.md": "experiments_r5.csv와 종합 보고서 28절",
           "MODEL_EVALUATION.md": "종합 보고서 14~25절", "REALTIME_CORRECTION_REPORT.md": "종합 보고서 13~16절", "SUPPLY_DEMAND_REPORT.md": "종합 보고서 17절", "EXCHANGE_RATE_REPORT.md": "종합 보고서 18절",
           "MARKET_REGIME_REPORT.md": "종합 보고서 19절", "LIVE_FORECAST_STATUS.md": "종합 보고서 29절", "R4_EXTERNAL_REVIEW_FIXES.md": "종합 보고서 4절"}
RECOMPUTE = '''"""묶음의 csv만으로 주요 숫자를 다시 계산한다.  python reproduction/recompute.py  (묶음 폴더에서)"""
import json
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
d = pd.read_csv(here.parent / "data/realtime_correction_predictions.csv")
d = d[(d.k == 1) & d.on.isin([8, 15, 22, 28]) & (d.goal <= "2022-07")].dropna(subset=["actual", "oper", "mtd_05"])
got = {}
for item, g in d.groupby("item"):
    for m in ("oper", "mtd_05"):
        got[f"{item}_next_month_{m}"] = round(float(((g[m] / g.actual - 1).abs() * 100).mean()), 3)
c = pd.read_csv(here.parent / "data/monthly_predictions.csv")
c = c[(c.k == 1) & c.goal.between("2022-01", "2026-12") & c.same_kind]  # 품종이 바뀌는 달은 따로 채점한다
for item, g in c.groupby("item"):
    g = g.dropna(subset=["actual", "oper_live", "stack"])
    for m in ("oper_live", "stack"):
        got[f"{item}_next_month_{m}"] = round(float(((g[m] / g.actual - 1).abs() * 100).mean()), 3)
want = json.loads((here / "expected.json").read_text())
bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) is None or abs(got[k] - v) > 0.002}
print(json.dumps(got, indent=1, ensure_ascii=False))
print("일치" if not bad else f"다름: {bad}")
raise SystemExit(1 if bad else 0)
'''


def experiments(judge: pd.DataFrame) -> list[dict]:
    rows = []
    for (bundle, item, target, method), g in judge.groupby(["bundle", "item", "target", "method"], sort=False):
        order = ["REJECTED", "INCONCLUSIVE", "EXPERIMENTAL", "BACKTEST_PASSED"]
        rows.append({"experiment_id": f"R5-{bundle}-{item}-{target}-{method}", "bundle": bundle, "item": item, "target": target, "method": method, "primary": bool(g.get("primary", pd.Series([False])).iloc[0]),
                     "n": int(g.n.iloc[0]), "mape": round(float(g.mape.iloc[0]), 4), "bases": {b: round(float(v), 4) for b, v in zip(g.base, g.base_mape)},
                     "decision": min(g.decision, key=order.index), "why": "; ".join(sorted({str(w) for w in g.why.dropna()}))})
    return rows


def predictions(out: Path) -> dict[str, pd.DataFrame]:
    won = lambda t, cols: t.assign(**{c: np.exp(t[c]).round(1) for c in cols if c in t})  # noqa: E731
    ls = pd.read_parquet(out / "dyn_ls.parquet")
    ls = ls.rename(columns={"H_0.5": "mtd_05", "last": "now_price"})
    ls.loc[ls.era == "old", ["now_price", "S_last"]] = np.nan  # 협회 화면의 하루 값과 그것을 되짚을 수 있는 칸은 싣지 않는다
    cols = ["oper", "mtd_05", "S_last", "reanchor", "I_item", "O_kalman", "now_price", "normal", "actual"]
    ls = won(ls, cols)[["item", "month", "on", "era", "k", "goal", *cols]]
    cr = pd.read_parquet(out / "dyn_crops.parquet").rename(columns={"H_0.5": "mtd_05", "last": "now_price"})
    cols = ["oper", "oper_live", "stack", "mtd_05", "reanchor", "now_price", "normal", "actual"]
    cr = won(cr, cols)[["item", "month", "on", "k", "goal", "same_kind", *cols]]
    rg = pd.read_parquet(out / "regime.parquet")
    cols = ["oper_live", "stack", "dma", "hard", "soft", "revert", "actual"]
    rg = won(rg, cols)[["item", "month", "on", "k", "goal", "risky", "weight_stack", *cols]]
    sp = pd.read_parquet(out / "supply.parquet")
    cols = [c for c in sp.columns if c.startswith(("struct", "oper")) or c in ("last", "normal", "supply_only", "actual")]
    sp = won(sp.assign(cut=sp.cut.astype(str), month=sp.month.astype(str), goal=sp.goal.astype(str)), cols)
    bulb = pd.read_parquet(out / "dyn_bulb.parquet")
    bulb = won(bulb, ["oper", "last", "actual", "bulb_clove", "bulb_half", "bulb_full", "ecm"]).drop(columns=["whole", "month_last", "price"], errors="ignore")
    return {"realtime_correction_predictions.csv": ls, "monthly_predictions.csv": cr, "market_regime_predictions.csv": rg, "supply_demand_predictions.csv": sp, "bulb_predictions.csv": bulb}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    top = args.to / "FARMPRICE_R5_REPORT_BUNDLE"
    shutil.rmtree(top, ignore_errors=True)
    for name in ("reports", "data", "charts", "reproduction/source", "reproduction/tests"):
        (top / name).mkdir(parents=True)
    exp = experiments(pd.read_csv(args.out / "judge.csv"))
    (DOCS / "experiments_r5.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exp), encoding="utf-8")
    for f in DOCS.glob("*.md"):
        shutil.copy(f, top / "reports" / f.name)
    for f in (DOCS / "charts").glob("*.png"):
        shutil.copy(f, top / "charts" / f.name)
    for f in sorted(args.out.glob("*.csv")):
        shutil.copy(f, top / "data" / NAMES.get(f.name, f.name))
    shutil.copy(DOCS / "data_catalog.csv", top / "data/data_inventory.csv")
    shutil.copy(DOCS / "experiments_r5.jsonl", top / "data/experiments_r5.jsonl")
    pd.DataFrame(exp).drop(columns="bases").to_csv(top / "data/experiments_r5.csv", index=False)
    live = DOCS / "live/forecasts.jsonl"
    pd.DataFrame([json.loads(x) for x in live.open(encoding="utf-8")]).to_csv(top / "data/shadow_forecasts.csv", index=False)
    pd.DataFrame([{"file": k, "where_or_why": v} for k, v in MISSING.items()]).to_csv(top / "data/missing_data_report.csv", index=False)
    tables = predictions(args.out)
    for name, t in tables.items():
        t.to_csv(top / "data" / name, index=False)
    for f in (ROOT / "scripts/research/r5").glob("*.py"):
        shutil.copy(f, top / "reproduction/source" / f.name)
    shutil.copy(ROOT / "tests/test_research_r5.py", top / "reproduction/tests/test_research_r5.py")
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    ape = lambda g, m: round(float(((g[m] / g.actual - 1).abs() * 100).mean()), 3)  # noqa: E731
    ls, cr = tables["realtime_correction_predictions.csv"], tables["monthly_predictions.csv"]
    ls = ls[(ls.k == 1) & ls.on.isin([8, 15, 22, 28]) & (ls.goal <= "2022-07")].dropna(subset=["actual", "oper", "mtd_05"])
    cr = cr[(cr.k == 1) & cr.goal.between("2022-01", "2026-12") & cr.same_kind]
    want = {f"{i}_next_month_{m}": ape(g, m) for i, g in ls.groupby("item") for m in ("oper", "mtd_05")}
    want |= {f"{i}_next_month_{m}": ape(g.dropna(subset=["actual", "oper_live", "stack"]), m) for i, g in cr.groupby("item") for m in ("oper_live", "stack")}
    (top / "reproduction/expected.json").write_text(json.dumps(want, indent=1), encoding="utf-8")
    import importlib.metadata as md

    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "matplotlib", "lightgbm", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need if any(d.metadata["Name"].lower() == n for d in md.distributions())))
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "note": "Chronos-2는 별도 환경에서 돌린다"}, indent=1, ensure_ascii=False))
    schema = [{"file": f.name, "column": c, "type": str(t)} for f in sorted((top / "data").glob("*.csv")) for c, t in pd.read_csv(f, nrows=50).dtypes.items()]
    pd.DataFrame(schema).to_csv(top / "reproduction/data_schema.csv", index=False)
    (top / "reproduction/README.md").write_text("# 다시 계산하기\n\n- 묶음만으로: `python reproduction/recompute.py`. 예측 줄에서 주요 오차를 다시 계산해 `expected.json`과 견준다. 가격은 원 단위, 오차는 `|예측/실제 - 1|`의 평균이다.\n"
                                                "- 처음부터: 저장소의 `docs/research/round5/RESEARCH_STATE.md`에 적힌 순서로 `source/`의 코드를 돌린다. 협회 일별 원값은 이용 조건을 확인하지 못해 묶음에 없다. `fetch_kmta_daily.py`로 다시 받을 수 있다.\n"
                                                "- 협회 화면 구간(era=old)의 `now_price`와 `S_last`는 비워 두었다. 여러 날을 평균해 만든 예측(`mtd_05` 등)은 들어 있다.\n- 요청된 파일 가운데 없는 것과 그 까닭은 `data/missing_data_report.csv`.\n", encoding="utf-8")
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top)}\n" for p in files))
    with zipfile.ZipFile(args.to / "FARMPRICE_R5_REPORT_BUNDLE.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(q for q in top.rglob("*") if q.is_file()):
            z.write(p, p.relative_to(args.to))
    print(len(files) + 1, "files", round((args.to / "FARMPRICE_R5_REPORT_BUNDLE.zip").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
