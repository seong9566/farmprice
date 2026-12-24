"""6차 결과를 외부 검토용 묶음으로 만든다.

    python scripts/research/r6/bundle6.py --out out/r6 --to <묶음을 둘 폴더>      # 약 1분

협회(era old·week) 일별 원값과, 그것을 한 줄로 되짚을 수 있는 칸(마지막 가격, 3일 평균, 그 절반 보정, 본 거래일이 사흘 아래인 당월 평균류)은 비운다.
그 방법의 점수는 목표 달마다의 평균 오차(monthly_errors.csv)로 검산할 수 있다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from judge6 import ape

ROOT = Path(__file__).parents[3]
DOCS, TOP = ROOT / "docs/research/round6", "FARMPRICE_R6_REPORT_BUNDLE"
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
SOURCE = {"old": "협회 일별 화면", "week": "협회 주간 시황", "mid": "축평원 API(전체 등급)", "new": "축평원 API(공식 정의)", "aT": "aT 도매 일별"}
RENAME = {"verdicts.csv": "candidate_metrics.csv", "calibration.csv": "calibration_metrics.csv", "large_errors.csv": "large_error_cases.csv", "judge_adapt.csv": "statistical_tests.csv"}
MISSING = {
    "daily_predictions.csv": "6차는 하루 뒤 가격을 예측하지 않았다. 날마다 만든 다음 달 예측은 asof_day_predictions.csv",
    "live_evaluations.csv": "정답이 공개된 실전 기록이 아직 0건. 6차 첫 채점 가능일은 2027-02-03",
    "협회 일별 원값": "재배포 조건 미확인. scripts/research/r5/fetch_kmta_daily.py, r6/fetch_kmta_week.py로 다시 받아 확인",
    "다봄 부위별 원값": "축평원 승낙 필요. cut_transmission.csv에는 추정 결과만 있음",
    "농업관측 월보 PDF": "재배포 조건 미확인. krei_events.csv에 사건의 방향과 출처만 있음",
    "CRPS": "표본에서 직접 계산하지 않고 네 구간의 WIS로 대신함(calibration_metrics.csv의 wis)",
    "정육점 실제 매입 단가": "공개 연속 자료가 없음. 모든 구매 결과는 경락가로 한 가상 모의",
    "당시 발표값(수정 전 통계)": "기록이 없어 최신 값을 씀",
}
RECOMPUTE = '''"""묶음의 csv만으로 주요 숫자를 다시 계산해 expected.json과 견준다.  python reproduction/recompute.py"""
import json
from pathlib import Path

import pandas as pd

here = Path(__file__).parent
data = here.parent / "data"
got = {}
d = pd.read_csv(data / "asof_day_predictions.csv", low_memory=False)
d = d[d["예측 제외 사유"].isna()]
for (item, part), g in d.groupby(["품목", "평가 구간"]):
    for name, col in {"운영": "기존 운영 예측", "적응형": "R6 후보"}.items():
        got[f"{item}|{part}|{name}"] = round(float(((g[col] / g["실제 가격"] - 1).abs() * 100).mean()), 2)
m = pd.read_csv(data / "monthly_errors.csv")
for (item, part), g in m.groupby(["item", "part"]):
    got[f"{item}|{part}|마지막 가격 절반 보정"] = round(float((g.S_last * g.days).sum() / g.days.sum()), 2)
y = pd.read_csv(data / "yearahead_predictions.csv")
y = y[(y.month.str[-2:] == "11") & y.goal.between("2017-01", "2026-12")].dropna(subset=["actual"])
for item, g in y.groupby("item"):
    for c in ("oper", "level_shape"):
        got[f"{item}|연간|{c}"] = round(float(((g[c] / g.actual - 1).abs() * 100).mean()), 2)
i = pd.read_csv(data / "interval_predictions.csv")
i = i[(i.item == "beef") & (i.level == 0.8) & i.goal.between("2022-08", "2026-11")].dropna(subset=["actual"])
for name, g in i.groupby("method"):
    hit = ((g.actual >= g.low) & (g.actual <= g.high)).groupby(g.goal).mean()
    got[f"한우 80%|{name}"] = round(float(hit.mean() * 100), 1)
want = json.loads((here / "expected.json").read_text(encoding="utf-8")) if (here / "expected.json").exists() else {}
bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) is None or abs(got[k] - v) > 0.011}
if not want:
    (here / "expected.json").write_text(json.dumps(got, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(got, indent=1, ensure_ascii=False))
print("일치" if not bad else f"다름: {bad}")
raise SystemExit(1 if bad else 0)
'''


def won(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return t.assign(**{c: np.exp(t[c].astype(float)).round(1) for c in cols if c in t})


def rows(out: Path) -> pd.DataFrame:
    """농산물은 main, 축산은 빈 구간까지 이은 표. 평가 구간과 제외 사유를 붙인다."""
    d = pd.concat([pd.read_parquet(out / "scored_main.parquet").query("item not in ('pork', 'beef')"), pd.read_parquet(out / "scored_holdout.parquet")], ignore_index=True)
    past = pd.read_parquet(out / "scored_main.parquet").query("item in ('pork', 'beef')").set_index(["item", "month", "on", "k"])
    d["part"] = np.where(d["item"].isin(["pork", "beef"]), np.select([d.goal <= "2022-07", d.month.between("2022-08", "2025-01") & (d["item"] == "pork"), d.month.between("2023-01", "2025-12") & (d["item"] == "beef"), d.goal >= "2025-06"],
                         ["판정(~2022-07)", "새 구간", "새 구간", "다른 기간(2025-06~)"], "그 밖"), np.select([d.goal >= "2022-01", d.goal >= "2017-01"], ["판정(2022~)", "다른 기간(2017~2021)"], "그 밖"))
    # 판정 기간과 다른 기간의 축산 후보는 굳히기 전 본 채점(main) 값을 싣는다
    key = pd.MultiIndex.from_frame(d[["item", "month", "on", "k"]])
    use = key.isin(past.index) & d.part.isin(["판정(~2022-07)", "다른 기간(2025-06~)"]).to_numpy()
    cols = [c for c in past.columns if c in d and past[c].dtype.kind == "f"]
    d.loc[use, cols] = past.loc[key[use], cols].to_numpy()
    crop = ~d["item"].isin(["pork", "beef"])
    for n, c in (("S_last", "last"), ("S_mtd", "mtd"), ("S_ma3", "ma3"), ("S_ma7", "ma7")):
        d.loc[crop, n] = (d.oper + 0.5 * (d[c] - d.oper_now))[crop]
    simple = [c for c in ("last", "ma3", "ma7", "ma30", "mtd") if c in d]
    d["excluded"] = np.select([d.actual.isna(), d.oper.isna(), d.seen.fillna(0) == 0, d[simple].isna().any(axis=1) | (crop & d["stack"].isna())], ["정답 미공개", "운영 예측 없음", "이번 달 거래 없음(운영으로 되돌림)", "단순 기준이나 4차 후보 없음"], "")
    return d


def standard(d: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """지시문 18절의 공통 칸."""
    live = d["item"].isin(["pork", "beef"])
    w = weights[weights.method == "fixed_share"].dropna(subset=["box"])
    names = [c for c in w if c.startswith("M") and c[1].isdigit()]
    v = w[names].fillna(0).to_numpy()
    order = np.argsort(-v, axis=1)[:, :3]
    w = w.assign(best=[names[i[0]] for i in order], text=["; ".join(f"{names[j]}={v[r, j]:.2f}" for j in i) for r, i in enumerate(order)])
    left = d.assign(box=np.minimum((d.s.fillna(0) * 3).astype(int), 2).astype(float), row=np.arange(len(d))).sort_values("on")
    w = w.sort_values("on_from")[["item", "month", "k", "box", "on_from", "best", "text"]]
    j = pd.merge_asof(left, w, left_on="on", right_on="on_from", by=["item", "month", "k", "box"]).sort_values("row")
    hide = d.era.isin(["old", "week"]).to_numpy()
    base = np.where(live, d["last"], d["last"])
    new = np.exp(d.adapt_smooth)
    return pd.DataFrame({
        "품목": d["item"].map(KO).to_numpy(), "예측 기준일": pd.to_datetime(d.origin).dt.date.to_numpy(), "데이터 마감일": pd.to_datetime(d.date).dt.date.to_numpy(), "실제 데이터 공개일": pd.to_datetime(d.known_at).dt.date.to_numpy(), "목표 기간": d.goal.to_numpy(),
        "몇 달 뒤": d.k.to_numpy(), "실제 가격": np.exp(d.actual).round(1).to_numpy(), "기존 운영 예측": np.exp(d.oper).round(2).to_numpy(), "단순 기준 예측": np.where(hide, np.nan, np.exp(base).round(1)),
        "R4 후보": np.exp(d["stack"]).round(1).to_numpy(), "R5 후보": np.where(live & ~(hide & (d.seen.fillna(0) < 3)), np.exp(d.mtd_05).round(1), np.nan), "R6 후보": new.round(2).to_numpy(),
        "모델 선택 결과": j.best.to_numpy(), "모델별 가중치": j.text.to_numpy(), "보정 전 가격": np.exp(d.oper).round(2).to_numpy(), "보정 후 가격": new.round(2).to_numpy(), "오차": ape(d.adapt_smooth, d.actual).round(3), "평가 구간": d.part.to_numpy(),
        "데이터 출처 구분": d.era.map(SOURCE).to_numpy(), "가격 정의 일치 여부": d.definition.map({"A": "일치", "B": "다름(지난달 비율로 맞춤)"}).to_numpy(), "예측 제외 사유": d.excluded.replace("", None).to_numpy()})


def experiments(out: Path) -> pd.DataFrame:
    parts = [pd.read_csv(out / f"judge_{n}.csv") for n in ("adapt", "rev", "E", "F", "G")]
    t = pd.concat(parts, ignore_index=True)
    t["sample"] = t["sample"].fillna("common") if "sample" in t else "common"
    t.insert(0, "experiment_id", ["R6-" + "-".join(map(str, r)) for r in t[["bundle", "item", "target", "method"]].to_numpy()])
    final = pd.read_csv(out / "verdicts.csv").set_index(["bundle", "item", "target", "method"]).final.to_dict()
    t["final_after_audit"] = [final.get(tuple(r)) or d for r, d in zip(t[["bundle", "item", "target", "method"]].to_numpy(), t.decision, strict=True)]
    # 독립 감사가 shock2를 식별 안 됨으로 내렸으므로 같은 묶음의 다른 표본 줄도 채택으로 읽지 않는다
    t.loc[(t.final_after_audit == "BACKTEST_PASSED") & (t.bundle == "SHOCK"), "final_after_audit"] = "REJECTED"
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    out, top = args.out, args.to / TOP
    shutil.rmtree(top, ignore_errors=True)
    for name in ("reports", "data", "charts", "reproduction/source", "reproduction/tests"):
        (top / name).mkdir(parents=True)
    save = lambda t, name: t.to_csv(top / "data" / name, index=False)
    for f in DOCS.glob("*.md"):
        shutil.copy(f, top / "reports" / f.name)
    shutil.copytree(DOCS / "notes", top / "reports/notes")
    for f in (DOCS / "charts").glob("*.png"):
        shutil.copy(f, top / "charts" / f.name)
    skip = {"judge_long.csv", "intl_monthly.csv", "krei_predictions.csv", "wx_predictions.csv", "fx_predictions.csv", "long_predictions.csv", "onion_predictions.csv", "fresh_predictions.csv", "retail_proxy.csv", "adapt_weights_main.csv", "adapt_weights_holdout.csv",
            "forecast_revisions.csv", "livestock_reconciliation.csv", "krei_events.csv"}
    for f in sorted(out.glob("*.csv")):
        if f.name not in skip:
            shutil.copy(f, top / "data" / RENAME.get(f.name, f.name))
    exp = experiments(out)
    save(exp, "experiments_r6.csv")
    (top / "data/experiments_r6.jsonl").write_text("".join(json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}, ensure_ascii=False) + "\n" for r in exp.to_dict("records")), encoding="utf-8")
    d = rows(out)
    weights = pd.concat([pd.read_csv(out / "adapt_weights_main.csv").query("item not in ('pork', 'beef')"), pd.read_csv(out / "adapt_weights_holdout.csv")])
    save(weights.round(4), "adaptive_model_weights.csv")
    one = d[d.k == 1]
    table = standard(d, weights)
    k = d.k.to_numpy()
    save(table[k == 1], "asof_day_predictions.csv")
    save(table[(k == 1) & (d.on == 23).to_numpy()], "asof_23_predictions.csv")
    save(table[(k == 1) & (d.on == 28).to_numpy()], "asof_28_predictions.csv")
    save(table[d.on.isin([8, 15, 22, 28]).to_numpy()], "monthly_predictions.csv")
    hide = one.era.isin(["old", "week"])
    ids = ["item", "month", "on", "k", "goal", "part"]
    combos = ["oper", "adapt_smooth", "smooth_day", "smooth_free", "fixed_share", "fixed_share_arith", "fixed_share_day", "hedge", "ewa_fade", "bma", "stacking", "dynamic_pick", "gated_mix", "inverse_mse", "switch", "M16_equal", "actual"]
    w = won(one[[*ids, "s", *combos]].round({"s": 3}), combos)
    w.loc[hide, "dynamic_pick"] = np.nan  # 마지막 가격을 고른 날은 협회 원값과 같다
    save(w, "adaptive_model_predictions.csv")
    fix = ["oper", "oper_now", "mtd_05", "S_mtd", "S_last", "S_ma3", "S_ma7", "reanchor", "actual"]
    c = won(one[[*ids, "seen", *fix]], fix)
    c.loc[hide, ["S_last", "S_ma3"]] = np.nan
    c.loc[hide & (one.seen.fillna(0) < 3), ["mtd_05", "S_mtd", "S_ma7", "reanchor"]] = np.nan
    save(c, "correction_predictions.csv")
    shock = ["shock2", "shock2_t", "local_level", "local_trend", "damped_trend", "mean_revert"]
    s = one[one["item"].isin(["pork", "beef"])]
    save(won(s[[*ids, "oper", *shock, "actual"]], ["oper", *shock, "actual"]).join(s[["slow", "fast"]].where(~s.era.isin(["old", "week"])).round(4)), "shock_decomposition.csv")
    keep = one[(one.excluded == "") | (one.excluded == "정답 미공개")]
    keep = keep[keep.actual.notna()]
    meth = ["oper", "last", "ma3", "ma7", "ma30", "mtd", "S_mtd", "mtd_05", "S_last", "S_ma3", "S_ma7", "reanchor", "stack", *combos[1:-1], *shock]
    e = pd.DataFrame({m: ape(keep[m], keep.actual) for m in meth}).assign(item=keep["item"].map(KO).to_numpy(), part=keep.part.to_numpy(), goal=keep.goal.to_numpy())
    g = e.groupby(["item", "part", "goal"])
    save(g.mean().round(4).assign(days=g.size()).reset_index(), "monthly_errors.csv")
    logs = {"yearahead_predictions.csv": "long_predictions.csv", "onion_predictions.csv": "onion_predictions.csv", "weather_predictions.csv": "wx_predictions.csv", "krei_predictions.csv": "krei_predictions.csv", "exchange_rate_predictions.csv": "fx_predictions.csv"}
    for name, src in logs.items():
        t = pd.read_csv(out / src)
        price = [c for c in t if t[c].dtype.kind == "f" and t[c].abs().median() > 5 and t[c].max() < 14]
        save(won(t, price), name)
    shutil.copy(top / "data/yearahead_predictions.csv", top / "data/long_term_predictions.csv")
    r = pd.read_csv(out / "forecast_revisions.csv")
    save(won(r, ["oper", "last", "normal", "supply_only", "actual", "last_year", "normal_now", "rev_corr", "rev_only", "bias_only", "rev_rich"]).round(5), "forecast_revisions.csv")
    q = pd.read_csv(out / "livestock_reconciliation.csv")
    save(q.drop(columns=["simple", "weighted"]), "livestock_reconciliation.csv")
    i = pd.read_parquet(out / "interval_predictions.parquet").query("center == 'oper' and goal >= '2017-01'")
    i = i[i.on.isin([8, 15, 22, 23, 28]) | ((i["item"] == "beef") & (i.level == 0.8))]
    save(won(i, ["actual", "forecast", "low", "high"]).drop(columns=["sigma"]).round({"s": 3}), "interval_predictions.csv")
    p = pd.read_parquet(out / "probabilities.parquet")
    p = p[p.goal >= "2017-01"]
    save(won(p, ["actual", "forecast"]).drop(columns=["ma7", "season_forecast"]).round(4), "direction_predictions.csv")
    save(p[["item", "month", "on", "goal", "center", "move", "p_surge", "p_crash", "base_surge", "base_crash", "surge_at", "crash_at"]].round(4), "surge_crash_predictions.csv")
    save(pd.read_csv(out / "krei_events.csv").drop(columns="text"), "krei_events.csv")  # 월보 원문 문장은 싣지 않는다
    parts = [pd.read_csv(out / n) for n in ("ablation_E.csv", "ablation_F.csv")]
    save(pd.concat(parts, ignore_index=True), "ablation_results.csv")
    save(pd.read_csv(out / "adapt_weights_main.csv").query("method == 'adapt_smooth'").groupby(["item", "k"])[["ma7_a", "ma7_s", "mtd_a", "mtd_s", "last_a", "last_s"]].agg(["mean", "std", "last"]).round(4).pipe(lambda t: t.set_axis(["_".join(c) for c in t.columns], axis=1)).reset_index(), "feature_contributions.csv")
    save(exp[["experiment_id", "decision", *[c for c in ("without_best_year", "without_worst_year", "last3", "last5", "tail_change") if c in exp]]], "robustness_checks.csv")
    base = pd.concat([pd.read_csv(out / f"asof_year_{t}.csv").assign(data=t) for t in ("main", "holdout")])
    save(base[["data", "item", "year", "n", "goals", *[c for c in ("oper", "last", "ma3", "ma7", "ma30", "mtd", "S_last", "mtd_05", "stack") if c in base]]].round(3), "baseline_metrics.csv")
    for n in ("data_inventory.csv", "data_availability.csv"):
        shutil.copy(DOCS / n, top / "data" / n)
    save(pd.DataFrame([{"file_or_data": a, "where_or_why": b} for a, b in MISSING.items()]), "missing_data_report.csv")
    save(pd.DataFrame([json.loads(x) for x in (DOCS / "live/forecasts.jsonl").open(encoding="utf-8")]), "live_forecasts.csv")
    save(pd.DataFrame(columns=["forecast_id", "revision", "evaluated_at", "actual_price", "ape"]), "live_evaluations.csv")
    for f in (ROOT / "scripts/research/r6").glob("*.py"):
        shutil.copy(f, top / "reproduction/source" / f.name)
    for f in (ROOT / "tests").glob("test_research_r6*.py"):
        shutil.copy(f, top / "reproduction/tests" / f.name)
    (top / "reproduction/recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    need = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels", "numba", "matplotlib", "lightgbm", "holidays", "pytest"]
    (top / "reproduction/requirements.txt").write_text("".join(f"{n}=={md.version(n)}\n" for n in need))
    (top / "reproduction/environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "note": "Chronos-2(M13의 재료 하나)는 별도 환경에서 돌린다"}, indent=1, ensure_ascii=False), encoding="utf-8")
    schema = [{"file": f.name, "column": c, "type": str(t)} for f in sorted((top / "data").glob("*.csv")) for c, t in pd.read_csv(f, nrows=50).dtypes.items()]
    pd.DataFrame(schema).to_csv(top / "reproduction/data_schema.csv", index=False)
    (top / "reproduction/README.md").write_text(
        "# 다시 계산하기\n\n- 묶음만으로: `python reproduction/recompute.py`. 예측 줄에서 주요 오차를 다시 계산해 `expected.json`과 견준다. 가격은 원, 오차는 `|예측/실제 - 1|`의 평균(%)이다. 싣는 가격을 반올림해 보고서와 0.01 다를 수 있다(양파 연간 21.29와 21.30).\n"
        "- `asof_day_predictions.csv`에서 `예측 제외 사유`가 빈 줄이 보고서의 공통 표본이다.\n"
        "- 협회 일별 원값은 재배포 조건을 확인하지 못해 뺐다. 그래서 돼지 2022-07 이전과 2022-08~2025-01, 한우 2015-02 이전과 2023~2025의 마지막 가격 계열은 줄 단위로 비어 있고, 목표 달마다의 평균 오차 `monthly_errors.csv`로만 검산할 수 있다. 이 값들은 묶음만으로 처음부터 다시 만들 수 없다.\n"
        "- 처음부터: 저장소에서 `docs/research/round6/RESEARCH_STATE.md`의 순서대로 돌린다. `source/`는 저장소의 `scripts/research/r6/`과 같고 r2~r5 코드에 기대므로 이 폴더만으로는 돌지 않는다.\n- 요청된 파일 가운데 없는 것과 까닭은 `data/missing_data_report.csv`.\n", encoding="utf-8")
    import subprocess
    import sys

    for _ in range(2):  # 처음에는 expected.json을 만들고, 두 번째에는 견준다
        done = subprocess.run([sys.executable, "reproduction/recompute.py"], cwd=top, capture_output=True, text=True, check=True)
    print(done.stdout[-3200:])
    files = sorted(p for p in top.rglob("*") if p.is_file())
    (top / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(top)}\n" for p in files), encoding="utf-8")
    with zipfile.ZipFile(args.to / f"{TOP}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(q for q in top.rglob("*") if q.is_file()):
            z.write(p, p.relative_to(args.to))
    print(len(files) + 1, "files", round((args.to / f"{TOP}.zip").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
