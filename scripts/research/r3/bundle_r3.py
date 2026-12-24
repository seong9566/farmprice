"""3차 결과 묶음: 예측 csv, 그림, 평가 문서, 재현 자료, ZIP.

    python scripts/research/r3/bundle_r3.py --results data/processed/research-r3 --out reports/r3-comprehensive [--forecast-2027 <csv>]

- 결과 폴더의 파일만 읽는다. 없는 자료는 만들지 않고 data/MISSING.md에 까닭을 적는다.
- 다봄(ekapepia.com) 자료의 값은 넣지 않는다(오차율만). 키와 개인정보도 넣지 않는다.
- 로그로 저장된 예측은 원/kg으로 바꿔 싣는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).parents[3]
DOCS = ROOT / "docs/research/round3"
NAME = {"onion": "양파", "garlic": "깐마늘", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
TARGET = {"current_month": "이번 달 평균", "next_calendar_month": "다음 달 평균", "month_2": "두 달 뒤 평균", "month_3": "석 달 뒤 평균",
          "d1": "1일 뒤", "d3": "3일 뒤", "d7": "7일 뒤", "d14": "14일 뒤", "d30": "30일 뒤", "avg7": "앞으로 7일 평균", "avg30": "앞으로 30일 평균",
          "next_month": "다음 달 평균"}
ORDER = ["onion", "garlic", "bulb", "clove", "apple", "pear", "beef", "pork"]
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#9aa0a6", "#1e9e6a"
SECRET = re.compile(r"(serviceKey=\w|DATA_GO_KR_SERVICE_KEY\s*=\s*\S|KOSIS_API_KEY\s*=\s*\S|sk-[A-Za-z0-9]{20,}|@gmail\.com|@naver\.com)", re.I)


def version() -> str:
    return subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def table(d: pd.DataFrame, digits: int = 2) -> str:
    """마크다운 표."""
    def cell(x) -> str:
        if isinstance(x, (float, np.floating)):
            return "" if x != x else f"{x:,.{digits}f}"
        if isinstance(x, (bool, np.bool_)):
            return "예" if x else "아니오"
        return "" if x is None else str(x).replace("|", "/")
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(cell(x) for x in row) + " |" for row in d.itertuples(index=False))


def named(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for col, book in (("item", NAME), ("series", NAME), ("target", TARGET)):
        if col in d:
            d[col] = d[col].map(lambda x: book.get(x, x))
    return d


# ------------------------------------------------------------ 자료

def wide_to_won(d: pd.DataFrame, keys: list[str], models: list[str], code: str) -> pd.DataFrame:
    """로그 가격의 넓은 표를 원/kg으로. 열: 기준일, 목표, 실제, 모델별 예측."""
    out = d[keys].copy()
    out["current_price"] = np.exp(d.now).round(1)
    out["actual"] = np.exp(d.actual).round(1)
    for m in models:
        if m in d:
            out[f"pred_{m}"] = np.exp(d[m]).round(1)
    out["model_version"] = code
    return out.rename(columns={"date": "prediction_origin", "goal": "target_month"})


def data(results: Path, out: Path, forecast_2027: Path | None, code: str) -> list[tuple[str, str]]:
    """묶음의 data/를 채우고, 못 넣은 것을 (이름, 까닭)으로 돌려준다."""
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    rows = [json.loads(x) for x in (DOCS / "experiments_r3.jsonl").read_text(encoding="utf-8").splitlines()]
    shutil.copy(DOCS / "experiments_r3.jsonl", out / "experiments_r3.jsonl")
    flat = pd.DataFrame([{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows])
    flat.to_csv(out / "experiments_r3.csv", index=False, encoding="utf-8-sig")
    for name in ("baseline_metrics.csv", "yearahead_predictions.csv", "direction_predictions.csv", "seasonal_baseline_predictions.csv",
                 "direction_value.csv", "direction_calibration.csv", "direction_coverage_risk.csv", "livestock_reconcile.csv",
                 "settlement_dedup_compare.csv", "official_check.csv", "official_vs_daily_gap.csv", "regime_errors.csv",
                 "regime_after_spike.csv", "onion_storage_buckets.csv", "onion_storage_by_year.csv", "onion_ship_pace.csv",
                 "frost_r3_years.csv", "frost_r3_production.csv", "frost_r3_price_errors.csv", "cuts_r3_premises.csv", "cuts_r3_errors.csv",
                 "purchase_r3_value.csv", "purchase_r3_sensitivity.csv", "intervals.csv", "intervals_yearly.csv", "monthly_mix_unseen.csv",
                 "livestock_legacy_rerun.csv"):
        shutil.copy(results / name, out / name)
    judges = []
    for name, bundle in (("monthly_mix_judge.csv", None), ("livestock_daily_r3_judge.csv", "R3-LS"), ("regime_r3_judge.csv", "R3-REGIME"),
                         ("new_r3_crops_judge.csv", "R3-NEW-1"), ("new_r3_pork_judge.csv", "R3-NEW-2"), ("yearahead_r3_judge.csv", "R3-POOL/ONION"),
                         ("cuts_r3_judge.csv", "R3-CUT")):
        j = pd.read_csv(results / name)
        if bundle:
            j["bundle"] = bundle
        if name == "cuts_r3_judge.csv":  # 공적분 전제를 못 채운 오차수정 모형은 실험 기록에서 탈락이다
            coint = pd.read_csv(results / "cuts_r3_premises.csv").set_index(["source", "part"]).coint_p
            j["coint_p"] = [coint[(r.source, r.part)] for r in j.itertuples()]
            j["decision_raw"] = j.decision
            j["decision"] = np.where((j.coint_p >= 0.05) & j.method.isin(["ecm", "nardl", "ecm_stock"]), "REJECTED", j.decision)
        judges.append(j)
    pd.concat(judges, ignore_index=True).to_csv(out / "candidate_metrics.csv", index=False, encoding="utf-8-sig")

    mix = pd.read_parquet(results / "monthly_mix.parquet")
    mix = mix[mix.actual.notna()]
    wide_to_won(mix, ["item", "target", "date", "goal", "refresh", "shown", "on"], ["oper", "last", "season", "blend", "mix50", "mix_shrunk", "mix_h", "mtd", "ma7"],
                code).to_csv(out / "monthly_predictions.csv", index=False, encoding="utf-8-sig")
    shutil.copy(results / "livestock_monthly_predictions.csv", out / "monthly_predictions_livestock.csv")
    ls = pd.read_parquet(results / "livestock_daily_r3.parquet")
    models = [c for c in ls.columns if c.startswith(("ridge", "B"))]
    wide_to_won(ls[ls.actual.notna()], ["item", "target", "date", "goal"], models, code).to_csv(out / "daily_predictions.csv", index=False, encoding="utf-8-sig")
    reg = pd.read_parquet(results / "regime_r3.parquet")
    wide_to_won(reg[reg.actual.notna()], ["item", "target", "date", "level", "wild", "transition"], ["last", "ridge", "regime_ridge", "ms_ridge"],
                code).to_csv(out / "daily_predictions_crops.csv", index=False, encoding="utf-8-sig")
    pi = pd.read_parquet(results / "intervals_predictions.parquet")
    pi.assign(model_version=code).rename(columns={"date": "prediction_origin"}).to_csv(out / "interval_predictions.csv", index=False, encoding="utf-8-sig")
    shutil.copy(results / "purchase_r3_runs.csv", out / "purchase_simulations.csv")
    live = [json.loads(x) for x in (DOCS / "live/forecasts.jsonl").read_text(encoding="utf-8").splitlines()]
    pd.DataFrame(live).to_csv(out / "shadow_forecasts.csv", index=False, encoding="utf-8-sig")
    scores = DOCS / "live/scores.jsonl"
    if scores.exists() and scores.read_text(encoding="utf-8").strip():
        pd.DataFrame([json.loads(x) for x in scores.read_text(encoding="utf-8").splitlines()]).to_csv(out / "live_evaluations.csv", index=False, encoding="utf-8-sig")
    else:
        missing.append(("live_evaluations.csv", "채점된 실전 예측이 아직 없다. 첫 예측의 기준일이 2026-12-22이고 가장 이른 정답이 12월 말 뒤에 나온다."))
    missing.append(("shock_predictions.csv", "3차에서는 급등락 감지 모델을 새로 만들지 않았다. 2차 문턱을 다시 추정하지 않았기 때문이다. "
                                             "급등락 때의 범위 포함률은 intervals.csv의 cover80_big_move에 있다."))
    if forecast_2027 and forecast_2027.exists():
        shutil.copy(forecast_2027, out / "forecast_2027.csv")
    else:
        missing.append(("forecast_2027.csv", "3차는 운영 예측을 바꾸지 않았다. 2차 묶음의 같은 이름 파일과 같다."))
    missing.append(("돼지 부위별 가격 원값", "다봄(ekapepia.com) 자료는 사전 승낙 없이 제3자에게 줄 수 없어 오차율(cuts_r3_errors.csv)만 실었다. "
                                    "확보 절차는 reports/DATA_ACQUISITION.md에 있다."))
    missing.append(("변수 기여도 그림", "3차 후보는 대부분 가격만 쓰는 결합이라 변수 기여도가 없다. 축산 릿지의 특징 묶음별 오차(그림 06)로 대신한다."))
    inventory = [
        ("aT 일별 도매가(5대 도시 중도매)", "공공데이터포털 15156062", "2013-01~2026-12-22", "일", "공공누리", "예", "묶음에는 예측과 실제값만"),
        ("aT 월별 도매가", "공공데이터포털(aT)", "2011-01~2026-11", "월", "공공누리", "예", ""),
        ("축산물 경락가격 일별", "공공데이터포털 15057912(축산물품질평가원)", "돼지 2015-01~2019-06, 2025-02~2026-12-22 / 한우 2015~2022, 2026", "일", "무료, 제한 없음",
         "예", "돼지 2019-07~2025-01과 한우 2023~2025는 받는 중"),
        ("축산물 경락가격 월별", "축산물품질평가원", "2005-01~2026-11", "월", "무료", "예", ""),
        ("돼지 부위별 소비자가격, 포장육 가격", "축산유통정보 다봄", "2011~, 2019~", "월", "사전 승낙 없이 영리 이용·제3자 제공 불가", "아니오", "오차율만 실음"),
        ("도매시장 정산정보(양파·마늘·사과·배)", "농림축산식품부", "2020-01-03~2026-12-17", "거래", "공공 자료", "아니오(용량)", "정제 뒤 비교표만"),
        ("농업기상 산지 기온", "농촌진흥청", "2011~2026", "일", "공공 자료", "아니오(용량)", "냉해 지수 연도표만"),
        ("사과 만개일", "농촌진흥청", "2000~2026", "해", "공공 자료", "아니오", ""),
        ("농업관측 월보 수치", "한국농촌경제연구원", "~2026-12", "월", "출처 표시", "아니오", "운영 모델 입력"),
        ("생산량·재배면적", "통계청 KOSIS", "~2026", "해", "공공 자료", "아니오", ""),
        ("양파·마늘 민간 저장량", "없음(KREI R787에 조사값만)", "-", "-", "-", "없음", "공개 원자료를 찾지 못함"),
        ("실제 사업자 구매 기록", "없음", "-", "-", "-", "없음", "입력 틀과 합성 예시만"),
    ]
    pd.DataFrame(inventory, columns=["자료", "출처", "기간", "주기", "이용 조건", "묶음에 원자료 포함", "비고"]).to_csv(out / "data_inventory.csv", index=False, encoding="utf-8-sig")
    (out / "MISSING.md").write_text("# 묶음에 없는 자료와 까닭\n\n" + table(pd.DataFrame(missing, columns=["자료", "까닭"])) + "\n", encoding="utf-8")
    return missing


# ------------------------------------------------------------ 그림

def setup() -> None:
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True, "figure.dpi": 130, "font.size": 10})


def bars(ax, labels, series: dict[str, list[float]], colors: list[str], unit: str = "%") -> None:
    x, w = np.arange(len(labels)), 0.8 / len(series)
    for i, ((name, values), color) in enumerate(zip(series.items(), colors)):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, values, w * 0.92, label=name, color=color)
        ax.bar_label(b, fmt="%.1f", fontsize=7, padding=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel(unit)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8)


def charts(results: Path, out: Path) -> list[str]:
    setup()
    out.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / name)
        plt.close(fig)
        made.append(name)

    b = pd.read_csv(results / "baseline_metrics.csv").set_index("series").loc[["onion", "bulb", "clove", "apple", "pear", "beef", "pork"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars(ax, [NAME[i] if i != "bulb" else "통마늘" for i in b.index], {"운영 모델(12월 초 예측)": b.R3_CORRECTED_BASELINE.tolist(), "현재 가격 그대로": b.current_price_baseline.tolist()},
         [BLUE, GRAY])
    ax.set_title("품목별 오차: 전년 12월 초 예측으로 그해 1~12월을 맞힘 (2017~2026, MAPE)")
    save(fig, "01_error_by_item.png")

    j = pd.read_csv(results / "monthly_mix_judge.csv")
    j = j[(j.base == "oper") & (j.scope == "refresh_shown")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    for ax, target in zip(axes, ["current_month", "next_calendar_month", "month_2", "month_3"]):
        g = j[(j.target == target)]
        items = ["onion", "garlic", "apple", "pear"]
        pick = lambda m: [g[(g["item"] == i) & (g.method == m)].confirm.mean() for i in items]  # noqa: E731
        base = [g[(g["item"] == i)].confirm_base.mean() for i in items]
        series = {"운영": base, "반반 결합": pick("mix50")}
        if target == "current_month":
            series["이번 달 누적 평균"] = pick("mtd")
        bars(ax, [NAME[i] for i in items], series, [GRAY, BLUE, ORANGE])
        ax.set_title(TARGET[target] + " (2022~2026)")
    save(fig, "02_error_by_horizon.png")

    y = pd.read_csv(results / "yearahead_predictions.csv")
    y["year"] = y.target_month.str[:4].astype(int)
    by = y.groupby(["series", "year"]).ape_pct.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    for s, color in zip(["onion", "apple", "pear", "bulb", "pork", "beef"], [ORANGE, "#c0392b", GREEN, "#8e6bbf", BLUE, GRAY]):
        ax.plot(by.index, by[s], marker="o", ms=3.5, lw=1.6, label="통마늘" if s == "bulb" else NAME[s], color=color)
    ax.set_title("해마다의 오차: 전년 12월 초 예측 (MAPE, %)")
    ax.set_xticks(by.index)
    ax.legend(frameon=False, ncol=6, fontsize=8)
    save(fig, "03_error_by_year.png")

    mix = pd.read_parquet(results / "monthly_mix.parquet")
    g = mix[(mix["item"] == "onion") & (mix.target == "next_calendar_month") & mix.refresh & mix.actual.notna() & (mix.date >= "2022-01-01")]
    g = g.groupby("goal").tail(1)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = pd.PeriodIndex(g.goal, freq="M").to_timestamp()
    ax.plot(x, np.exp(g.actual), color="black", lw=1.8, label="실제 월평균")
    ax.plot(x, np.exp(g.oper), color=GRAY, lw=1.3, label="운영(전달 28일 무렵 예측)")
    ax.plot(x, np.exp(g.mix50), color=BLUE, lw=1.3, label="반반 결합")
    ax.set_title("양파 다음 달 평균: 예측과 실제 (원/kg)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "04_predicted_vs_actual_onion.png")

    d = pd.read_csv(results / "direction_value.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, scope, title in zip(axes, ["all", "C confidence>=0.7"], ["모든 예측", "확신 70% 이상만"]):
        g = d[d.scope == scope].set_index("item").reindex(["onion", "bulb", "clove", "apple", "pear", "beef", "pork"])
        bars(ax, ["통마늘" if i == "bulb" else NAME[i] for i in g.index], {"운영 모델": g.model_acc.fillna(0).tolist(), "계절 규칙": g.season_acc.fillna(0).tolist()}, [BLUE, GRAY])
        ax.set_title(f"방향 적중률, {title} (3분류, %)")
        ax.set_ylim(0, 105)
    save(fig, "05_direction_vs_season.png")

    c = pd.read_csv(results / "direction_calibration.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0.3, 1], [0.3, 1], color=GRAY, lw=1, ls="--")
    for item, color in zip(["onion", "apple", "pork", "beef"], [ORANGE, "#c0392b", BLUE, GREEN]):
        g = c[(c["item"] == item) & (c.method == c.method.iloc[0])]
        ax.plot(g.stated, g.right, marker="o", ms=4, color=color, label=NAME[item])
    ax.set_xlabel("모델이 말한 확신")
    ax.set_ylabel("실제로 맞은 비율")
    ax.set_title("방향 확률의 보정")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "06_calibration.png")

    ls = pd.read_csv(results / "livestock_daily_r3.csv").set_index(["item", "target"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, item in zip(axes, ["pork", "beef"]):
        t = ["d7", "d30", "avg30", "next_month"]
        g = ls.loc[item].loc[t]
        bars(ax, [TARGET[x] for x in t], {"현재 가격": g.B0_last.tolist(), "운영 월 예측": g.B5_oper.tolist(), "가격만 쓴 릿지": g.ridge_heads.tolist(),
                                          "＋명절": g.ridge_heads_holiday.tolist(), "＋등급": g.ridge_heads_grade.tolist()}, [GRAY, "#5f6368", BLUE, ORANGE, GREEN])
        ax.set_title(f"{NAME[item]} 단기 오차와 특징 묶음 ({'2025-05~2026-12' if item == 'pork' else '2026-04~12'}, MAPE)")
    save(fig, "07_livestock_feature_groups.png")

    v = pd.read_csv(results / "purchase_r3_value.csv")
    g = v[(v["item"] == "onion") & (v.business != "작은 식당")]
    label = {"periodic": "정해진 날 정량", "ss": "재고 기준", "season": "계절", "ma": "이동평균", "oper": "운영 예측", "mix50": "반반 결합", "agree": "둘이 같을 때만", "perfect": "정답을 안다면"}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = list(label)
    bars(ax, [label[n] for n in names], {b: [g[(g.business == b) & (g.strategy == n)].saving_vs_periodic_pct.iloc[0] for n in names] for b in g.business.unique()}, [BLUE, ORANGE])
    ax.set_title("양파 구매 비용 절감: 정해진 날 정량 구매 대비 (가상 사업자, 2022~2026, %)")
    ax.tick_params(axis="x", labelsize=8)
    save(fig, "08_purchase_saving.png")

    p = pd.read_csv(results / "intervals.csv")
    g = p.groupby("method")[["cover80", "cover80_calm", "cover80_big_move"]].mean().loc[["resid_all", "resid_roll", "conformal", "aci", "conformal_vol", "qr", "state"]]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bars(ax, ["전체 잔차", "최근 잔차", "등각", "적응형 등각", "변동성 보정 등각", "분위 회귀", "상태별"],
         {"전체": g.cover80.tolist(), "평온한 때": g.cover80_calm.tolist(), "±10% 넘게 움직인 때": g.cover80_big_move.tolist()}, [BLUE, GREEN, ORANGE])
    ax.axhline(80, color="black", lw=0.8, ls="--")
    ax.set_title("80% 범위가 실제로 맞은 비율 (네 품목 여덟 기간 평균, %)")
    ax.tick_params(axis="x", labelsize=8)
    save(fig, "09_interval_coverage.png")

    f = pd.read_csv(results / "frost_r3_years.csv").dropna(subset=["x_index_change"])
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.scatter(f.x_index_change, f.y_log_yield_change * 100, color=BLUE)
    for r in f.itertuples():
        ax.annotate(str(r.year), (r.x_index_change, r.y_log_yield_change * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("냉해 지수의 변화")
    ax.set_ylabel("단수 변화 (%)")
    ax.set_title("사과 개화기 냉해 지수와 단수 (2014~2025)")
    save(fig, "10_frost_yield.png")

    s = pd.read_csv(results / "onion_storage_buckets.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars(ax, s.bucket.tolist(), {"운영(12월 초 예측)": s.base_ape.tolist(), "11월 가격 그대로": s.now_ape.tolist(), "평년": s.normal_ape.tolist()}, [BLUE, GRAY, ORANGE])
    ax.set_title("양파: 12월 초 예측의 시기별 오차 (2017~2026, MAPE)")
    save(fig, "11_onion_storage_periods.png")
    return made


# ------------------------------------------------------------ 평가 문서

def evaluation(results: Path) -> str:
    r = lambda name: pd.read_csv(results / name)  # noqa: E731
    s = json.loads((results / "r3_summary.json").read_text(encoding="utf-8"))
    parts = ["# 모델 평가 (3차)\n", "이 문서의 표는 `bundle_r3.py`가 결과 csv에서 만든다. 손으로 고치지 않는다. 기준과 가설은 [RESEARCH_PLAN_R3.md](RESEARCH_PLAN_R3.md), "
             "기준 수정은 [BASELINE_CORRECTIONS.md](BASELINE_CORRECTIONS.md).\n",
             "판정 단계: BASELINE, EXPERIMENTAL(주 후보가 아니라 참고), REJECTED, INCONCLUSIVE(표본이나 독립 구간 부족), BACKTEST_PASSED, "
             "INDEPENDENTLY_CONFIRMED(2013~2016에서도 확인), SHADOW. PRODUCTION_READY와 PRODUCTION은 3차에서 아무것도 주지 않았다.\n",
             "주의: 2022~2026년은 1·2차에서도 여러 번 쓴 기간이라 완전히 독립된 시험 자료가 아니다. 2013~2016년도 2차에서 한 번 썼다.\n"]
    b = named(r("baseline_metrics.csv"))[["name", "R2_LEGACY_reported", "R2_csv_recomputed", "R3_CORRECTED_BASELINE", "rows", "current_price_baseline",
                                           "same_month_last_year_baseline", "years_2017_2021", "years_2022_2026", "worst_year", "worst_year_mape", "bias_pct"]]
    b.columns = ["품목", "R2 보고서", "R2 csv", "R3 수정 기준", "건수", "현재 가격", "지난해 같은 달", "2017~21", "2022~26", "가장 나쁜 해", "그해 오차", "치우침(%)"]
    parts += ["## 1. 기준: 전년 12월 초 예측 (2017~2026, MAPE %)\n", table(b), ""]

    d = named(pd.DataFrame(s["direction"]))
    d.columns = ["품목", "범위", "건수", "모델 적중(%)", "계절 규칙 적중(%)", "둘이 다른 건수", "다를 때 모델 적중(%)", "계절 대비 Brier 기술", "더 안다"]
    parts += ["## 2. 방향 예측과 계절 규칙 (R3-DIR)\n", "3분류(±3% 안은 보합). \"더 안다\"는 사전에 정한 세 조건(둘이 다른 예측 30건 이상에서 모델이 55% 넘게 맞고, "
              "적중률 차이의 95% 구간이 0보다 크고, Brier 기술 점수가 양수)을 모두 채웠다는 뜻이다.\n", table(d), ""]

    m = pd.read_csv(results / "monthly_mix_judge.csv")
    m = m[m.method.isin(["mtd", "mix50", "last", "blend", "mix_shrunk", "mix_h"]) & (m.base == "oper") & (m.scope == "refresh_shown")]
    m = named(m)[["bundle", "item", "target", "method", "n", "windows", "confirm_base", "confirm", "relative_gain", "better_years", "ci_low", "ci_high", "dm_p", "floor_mape", "decision"]]
    m.columns = ["묶음", "품목", "대상", "방법", "건수", "독립 구간", "운영 오차", "후보 오차", "상대 개선", "나아진 해(5)", "구간 아래", "구간 위", "DM p", "더 단순한 방법", "판정"]
    parts += ["## 3. 이번 달 추정과 반반 결합 (R3-NOW, R3-MIX)\n", "확인 기간 2022~2026, 운영 모델이 값을 다시 계산한 날(8·15·22·28일 무렵)의 예측만 견줌. "
              "운영 오차는 월중 갱신을 넣은 값이다. 주 후보는 `mtd`(이번 달)와 `mix50`(나머지)이고 다른 방법은 참고다.\n", table(m, 3), ""]
    u = named(r("monthly_mix_unseen.csv"))
    u = u[u.method.isin(["mtd", "mix50"])][["item", "target", "method", "n", "base", "cand", "better_years", "years", "confirmed"]]
    u.columns = ["품목", "대상", "방법", "건수", "운영", "후보", "나아진 해", "해", "확인"]
    parts += ["### 2013~2016년 확인\n", table(u), ""]
    o = named(r("official_vs_daily_gap.csv"))
    o.columns = ["품목", "달 수", "평균 차이(%)", "절대 차이(%)", "기준을 옮긴 뒤 절대 차이(%)"]
    parts += ["### 일별 평균과 공식 월평균의 차이\n", table(o), ""]

    ls = named(r("livestock_daily_r3.csv"))
    ls = ls[["item", "target", "n", "B0_last", "B1_ma7", "B2_ma30", "B3_last_year", "B4_season", "B5_oper", "B6_ai_season", "ridge", "ridge_heads",
             "ridge_heads_dow", "ridge_heads_workdays", "ridge_heads_holiday", "ridge_heads_grade", "ridge_heads_slaughter"]]
    ls.columns = ["품목", "대상", "건수", "B0 현재가", "B1 7일 평균", "B2 30일 평균", "B3 지난해", "B4 계절", "B5 운영", "B6 Chronos-2", "릿지", "릿지(마릿수 가중)",
                  "＋요일", "＋작업일", "＋명절", "＋등급", "＋도축"]
    f = named(r("livestock_daily_r3_final.csv"))
    f.columns = ["품목", "대상", "최종 판정"]
    parts += ["## 4. 축산 단기 (R3-LS)\n", "확인 기간: 돼지 2025-05~2026-12, 한우 2026-04~12. 30일 넘는 대상은 독립 구간이 돼지 18~19개, 한우 7~8개뿐이라 통과 판정을 낼 수 없었다. MAPE %. 판정에 쓴 값은 기준과 후보가 모두 있는 날만 써서 이 표와 소수점이 조금 다를 수 있다.\n", table(ls), "",
              "주 후보 `ridge_heads`의 최종 판정(현재 가격, 운영, 계절 세 기준을 모두 이겨야 함):\n", table(f), ""]
    rec = r("livestock_reconcile.csv")
    rec = named(rec.assign(simple=rec.simple_mean_gap_pct.abs(), heads=rec.heads_weighted_gap_pct.abs()).groupby(["item", "era"])[["simple", "heads"]].mean().reset_index())
    rec["era"] = rec.era.map({"old": "옛 자료", "new": "새 자료"})
    rec.columns = ["품목", "자료", "단순 평균과 공식의 차이(%)", "마릿수 가중과 공식의 차이(%)"]
    leg = named(r("livestock_legacy_rerun.csv"))
    parts += ["### 일별 자료와 공식 월평균\n", table(rec, 3), "", "### 2차 탐색 결과의 재계산 (옛 자료의 앞 60%로 배우고 뒤 40%를 채점, 현재 가격 대 릿지)\n", table(leg, 2), ""]

    p = pd.read_csv(results / "intervals.csv")
    g = p.groupby("method")[["cover50", "cover80", "cover90", "width80", "cover80_calm", "cover80_big_move", "calibration_error"]].mean().reset_index()
    g.columns = ["방법", "50% 포함", "80% 포함", "90% 포함", "80% 폭(%)", "평온한 때 80%", "±10% 넘게 움직인 때 80%", "보정 오차"]
    w = p[p.method == "conformal"].pivot_table(index="item", columns="target", values="width80")[["d1", "d3", "d7", "d14", "d30", "avg7", "avg30", "next_month"]].reset_index()
    w = named(w).rename(columns=TARGET).rename(columns={"item": "품목"})
    ok = named(p[p.decision == "BACKTEST_PASSED"])[["item", "target", "method", "n", "cover80", "width80", "wis_vs_ref"]]
    ok.columns = ["품목", "대상", "방법", "건수", "80% 포함", "80% 폭(%)", "점수 개선(비율)"]
    parts += ["## 5. 예측 범위 (R3-PI)\n", "점 예측은 오늘 가격. 정답이 공개된 잔차만 썼다. 네 품목 × 여덟 기간 평균.\n", table(g), "", "등각 범위의 80% 폭(%)은 기간이 짧을수록 좁다.\n",
              table(w), "", "주 후보 `conformal_vol`이 통과한 곳:\n", table(ok, 3), ""]

    ya = named(r("yearahead_r3_judge.csv"))[["item", "candidate", "primary", "select_base", "select", "confirm_base", "confirm", "better_years", "tail_base", "tail", "decision"]]
    ya.columns = ["품목", "후보", "주 후보", "고르는 기간 기준", "고르는 기간 후보", "확인 기준", "확인 후보", "나아진 해(5)", "큰 오차 기준", "큰 오차 후보", "판정"]
    sb = r("onion_storage_buckets.csv")
    sb.columns = ["시기", "운영", "11월 가격 그대로", "평년", "지난해", "되돌림 후보"]
    parts += ["## 6. 탄력성 나눠 쓰기와 양파 저장 기간 (R3-POOL, R3-ONION)\n", "1차 기준(0.3%p, 다섯 해 중 네 해). 확인 2022~2026.\n", table(ya, 3), "",
              "양파 12월 초 예측의 시기별 오차(2017~2026, MAPE %):\n", table(sb), ""]

    fr = json.loads((results / "frost_r3_summary.json").read_text(encoding="utf-8"))
    fp = r("frost_r3_production.csv")
    fp.columns = ["해", "지수 변화", "단계", "실제 단수 변화(%)", "5년 평균 예측", "선형 예측", "단계 예측", "5년 평균 오차", "선형 오차", "단계 오차"]
    fe = r("frost_r3_price_errors.csv")
    fe.columns = ["해", "운영 오차", "선형 보정", "단계 보정", "단계"]
    parts += ["## 7. 사과 냉해 (R3-FROST)\n",
              f"냉해 지수와 단수 변화의 상관 {fr['pearson']:.2f}({fr['years']}해, {fr['first']}~{fr['last']}), 순위 상관 {fr['spearman']:.2f}, 부트스트랩 95% 구간 "
              f"{fr['boot_low95']:.2f}~{fr['boot_high95']:.2f}, 한 해씩 뺀 범위 {fr['loo_min']:.2f}~{fr['loo_max']:.2f}, 2020·2023년을 뺀 값 {fr['without_2020_2023']:.2f}. "
              f"단계 보정(`frost_step`)은 문턱을 넘은 {len(fr['flagged_years'])}해 중 {fr['flagged_better']}해만 가격 오차가 줄어 탈락. 2026년은 {fr['stage_2026']} 단계.\n",
              table(fp), "", "가격 오차(그해 8월~이듬해 7월 사과, MAPE %):\n", table(fe), ""]

    rg = named(r("regime_errors.csv"))
    rg = rg[rg.target.isin(["30일 뒤", "다음 달 평균"])][["item", "target", "state", "n", "last", "blend"]]
    rg.columns = ["품목", "대상", "상태", "건수", "현재 가격", "2차 일별 모델"]
    sp = named(r("regime_after_spike.csv"))
    sp.columns = ["품목", "급등 횟수", "절반 되돌아오는 날(중앙값)", "30일 안에 되돌아온 비율(%)", "60일 뒤에도 높은 비율(%)"]
    parts += ["## 8. 시장 상태 (R3-REGIME)\n", "상태는 그날까지의 가격으로만 정했다(실시간 확률). 상태별 릿지 `regime_ridge`는 16곳 모두 탈락.\n", table(rg), "",
              "급등(30일에 15% 넘게 오름) 뒤의 움직임:\n", table(sp, 1), ""]

    cj = pd.read_csv(results / "cuts_r3_judge.csv")
    coint = pd.read_csv(results / "cuts_r3_premises.csv").set_index(["source", "part"]).coint_p
    weak = np.array([coint[(r.source, r.part)] >= 0.05 for r in cj.itertuples()]) & cj.method.isin(["ecm", "nardl", "ecm_stock"]).to_numpy()
    cj["decision"] = np.where(weak & (cj.decision != "REJECTED"), "REJECTED(공적분 전제 미충족)", cj.decision)  # 실험 기록과 같은 규칙
    cj["source"] = cj.source.map({"consumer": "소비자가격", "pack": "포장육 가격"})
    cj = cj[cj.method.isin(["lag", "ecm", "nardl"])][["source", "part", "lead", "method", "n", "by_part", "flat", "candidate_mape", "better_years", "years", "decision"]]
    cj.columns = ["가격", "부위", "기간", "방법", "건수", "부위 가격만", "현재 가격", "후보", "나아진 해", "해", "판정"]
    cp = pd.read_csv(results / "cuts_r3_premises.csv")
    cp["source"] = cp.source.map({"consumer": "소비자가격", "pack": "포장육 가격"})
    cp = cp[["source", "part", "months", "coint_p", "bic_lags", "up_first_month", "down_first_month", "wald_p_first_month_same", "up_total", "down_total", "wald_p_total_same", "adjust_speed"]]
    cp.columns = ["가격", "부위", "달 수", "공적분 p", "시차(BIC)", "오를 때 첫 달 전달", "내릴 때 첫 달 전달", "첫 달 같음 p", "오를 때 누적", "내릴 때 누적", "누적 같음 p", "조정 속도"]
    parts += ["## 9. 돼지 부위별 가격 전이 (R3-CUT)\n", "원값은 이용 조건 때문에 싣지 않는다. 오차율(MAPE %)과 계수만 적는다. 납품가격 자료가 없어 포장육 가격이 대리 변수다.\n",
              "전제 검정:\n", table(cp, 3), "", "예측 오차:\n", table(cj), ""]

    v = pd.read_csv(results / "purchase_r3_value.csv")
    v = named(v)[["item", "business", "strategy", "saving_vs_periodic_pct", "saving_vs_ss_pct", "saving_vs_ma_pct", "years", "years_beat_both", "forecast_value"]]
    v.columns = ["품목", "사업자", "전략", "정량 구매 대비(%)", "재고 기준 대비(%)", "이동평균 대비(%)", "해", "둘 다 이긴 해", "예측 가치 인정"]
    sv = pd.read_csv(results / "purchase_r3_sensitivity.csv")
    sv = sv[(sv["item"] == "onion") & (sv.strategy == "agree")][["case", "saving_vs_periodic_pct", "saving_vs_ss_pct", "saving_vs_ma_pct", "years_beat_both", "forecast_value"]]
    sv.columns = ["조건", "정량 구매 대비(%)", "재고 기준 대비(%)", "이동평균 대비(%)", "둘 다 이긴 해(5)", "예측 가치 인정"]
    parts += ["## 10. 구매 모의실험 (R3-BUY, 가상 사업자)\n", "예측 가치 인정: 예측을 쓰는 전략이 재고 기준과 이동평균 전략을 모두 1% 넘게, 다섯 해 중 네 해 이겨야 한다. "
              "전략 `perfect`는 정답을 미리 아는 참고 값이고 `agree`는 운영과 일별 모델이 같은 방향일 때만 움직인다.\n", table(v), "",
              "양파 저장고 도매상, `agree` 전략의 민감도:\n", table(sv), ""]

    n1 = named(r("new_r3_crops_judge.csv"))[["item", "target", "method", "primary", "n", "confirm_base", "confirm", "relative_gain", "better_years", "ci_high", "decision"]]
    n1.columns = ["품목", "대상", "방법", "주 후보", "건수", "운영", "후보", "상대 개선", "나아진 해(5)", "구간 위", "판정"]
    n2 = named(r("new_r3_pork_judge.csv"))[["target", "method", "base", "primary", "n", "windows", "confirm_base", "confirm", "ci_low", "ci_high", "decision"]]
    n2.columns = ["대상", "방법", "기준", "주 후보", "건수", "독립 구간", "기준 오차", "후보 오차", "구간 아래", "구간 위", "판정"]
    sh = r("onion_ship_pace.csv")
    sh.columns = ["작기", "가을 반입량(kg)", "날 수", "이듬해 봄 가격 변화(%)", "앞선 해들 대비 속도(%)"]
    parts += ["## 11. 새 가설 (R3-NEW)\n", "R3-NEW-1: 일별 가격에 바로 쓴 Chronos-2를 운영, 일별 모델과 셋이 평균(`tri_mix`).\n", table(n1, 3), "",
              "R3-NEW-2: 돼지 운영 월 예측과 일별 릿지의 평균(`oper_ridge`).\n", table(n2, 3), "",
              "## 12. 양파 가을 출하 속도 (R3-STOCK)\n", "정산정보의 9~11월 반입량. 해가 다섯뿐이라 판정 보류.\n", table(sh, 1), ""]
    return "\n".join(parts) + "\n"


def registry_doc() -> str:
    rows = [json.loads(x) for x in (DOCS / "experiments_r3.jsonl").read_text(encoding="utf-8").splitlines()]
    d = pd.DataFrame(rows)
    d["bundle"] = d.experiment_id.str.split("-").str[:2].str.join("-")
    count = d.pivot_table(index="bundle", columns="decision", values="experiment_id", aggfunc="count", fill_value=0)
    count["합계"] = count.sum(axis=1)
    count.loc["합계"] = count.sum()
    hyp = d.groupby("bundle").hypothesis.first().reset_index()
    hyp.columns = ["묶음", "가설(첫 줄)"]
    keep = d[d.decision.isin(["INDEPENDENTLY_CONFIRMED", "BACKTEST_PASSED", "SHADOW", "INCONCLUSIVE"])][
        ["experiment_id", "commodity", "forecast_horizon", "algorithm", "baseline", "sample_count", "independent_period_count", "improvement_pp", "relative_improvement", "decision"]]
    keep.columns = ["experiment_id", "품목", "대상", "방법", "기준", "건수", "독립 구간", "개선(%p)", "상대 개선", "판정"]
    why = d[d.decision == "REJECTED"].failure_reason.fillna("(적지 않음)").str.split("; ").explode().value_counts().head(12).reset_index()
    why.columns = ["탈락 까닭", "건수"]
    return "\n".join([
        "# 실험 목록 (3차)\n",
        f"기록 파일 [experiments_r3.jsonl](experiments_r3.jsonl) {len(d)}줄. 한 줄이 품목 × 대상 × 방법 × 기준 한 조합이고, 칸은 지침 23절의 27개다. 이 문서는 `bundle_r3.py`가 만든다.\n",
        f"줄 수와 가설 수는 다르다. 독립된 가설 묶음은 {d.bundle.nunique()}개다. 주 후보가 아닌 방법은 통과 조건을 채워도 EXPERIMENTAL로만 적는다(여러 개 중 좋은 것을 고르는 일을 막기 위해).\n",
        "## 묶음별 판정\n", table(count.reset_index().rename(columns={"bundle": "묶음"}), 0), "",
        "## 묶음별 가설\n", table(hyp), "",
        "## 탈락이 아닌 주 후보\n", table(keep, 3), "",
        "## 탈락 까닭(여러 까닭이 한 줄에 함께 있을 수 있음)\n", table(why, 0), "",
        "## 새 시험을 하기 전에\n", "`registry.tried(품목, 대상, 방법)`이 1·2·3차 기록에서 같은 조건을 찾아 준다. 같은 조건의 탈락 시험은 되풀이하지 않는다.\n"]) + "\n"


# ------------------------------------------------------------ 재현 자료와 ZIP

RECOMPUTE = '''"""묶음의 csv만으로 보고서의 대표 수치를 다시 계산한다. python reproduction/recompute.py (묶음 폴더에서)"""
import json
from pathlib import Path
import pandas as pd

D = Path(__file__).parents[1] / "data"
out = {}
y = pd.read_csv(D / "yearahead_predictions.csv")
y = y[y.user_term != "current_month"]  # 예측한 그달(전년 12월)은 대표값에 넣지 않는다
out["yearahead_mape"] = y.groupby("series").ape_pct.mean().round(2).to_dict()
m = pd.read_csv(D / "monthly_predictions.csv")
m = m[m.refresh & m.shown & (m.prediction_origin >= "2022-01-01")]  # 운영이 값을 다시 계산한 날, 화면에 있던 달
ape = lambda a, b: (a / b - 1).abs() * 100
for (item, target), g in m.groupby(["item", "target"]):
    out[f"monthly:{item}:{target}"] = {k: round(float(ape(g[f"pred_{k}"], g.actual).mean()), 2) for k in ("oper", "mix50", "mtd", "last") if f"pred_{k}" in g and g[f"pred_{k}"].notna().any()}
d = pd.read_csv(D / "daily_predictions.csv")
for (item, target), g in d.groupby(["item", "target"]):
    out[f"daily:{item}:{target}"] = {k: round(float(ape(g[f"pred_{k}"], g.actual).mean()), 2) for k in ("B0_last", "B5_oper", "ridge_heads")}
p = pd.read_csv(D / "direction_predictions.csv").merge(pd.read_csv(D / "seasonal_baseline_predictions.csv")[["item", "cut", "goal", "season_right", "season_rule"]], on=["item", "cut", "goal"])
hi = p[(p["item"] == "pork") & (p.confidence >= 0.7)]
out["pork_high_confidence"] = {"n": int(len(hi)), "model_acc": round(float(hi.model_right.mean() * 100), 2), "season_acc": round(float(hi.season_right.mean() * 100), 2),
                               "disagree": int((hi.model != hi.season_rule).sum())}
i = pd.read_csv(D / "interval_predictions.csv")
i = i[i.actual.notna()]
out["cover80"] = {m: round(float(((g.actual >= g.p10) & (g.actual <= g.p90)).mean() * 100), 2) for m, g in i.groupby("method")}
e = pd.read_csv(D / "experiments_r3.csv")
out["experiments"] = {"rows": int(len(e)), "decisions": e.decision.value_counts().to_dict()}
print(json.dumps(out, ensure_ascii=False, indent=1))
'''


def reproduction(out: Path, bundle: Path, code: str, tests: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(DOCS / "requirements-r3.txt", out / "requirements-r3.txt")
    (out / "recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    code_dir = out / "code"
    code_dir.mkdir(exist_ok=True)
    for path in sorted((ROOT / "scripts/research/r3").glob("*.py")):
        shutil.copy(path, code_dir / path.name)
    shutil.copy(ROOT / "tests/test_research_r3.py", code_dir / "test_research_r3.py")
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "code_version": code, "base_commit": "18cd1ffa53aa7a52c9252f044891d77016b94885",
           "packages": {p: metadata.version(p) for p in ("pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "statsmodels", "chronos-forecasting", "torch", "pyarrow", "matplotlib")},
           "tests": tests, "data_cutoff": "2026-12-22", "random_seeds": "부트스트랩·모의실험·LightGBM 모두 0"}
    (out / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    schema = []
    for path in sorted((bundle / "data").glob("*.csv")):
        d = pd.read_csv(path, nrows=200)
        rows = sum(1 for _ in path.open(encoding="utf-8-sig")) - 1
        schema += [{"file": path.name, "rows": rows, "column": c, "dtype": str(d[c].dtype), "example": "" if d[c].dropna().empty else str(d[c].dropna().iloc[0])[:60]} for c in d.columns]
    pd.DataFrame(schema).to_csv(out / "data_schema.csv", index=False, encoding="utf-8-sig")
    (out / "README.md").write_text(f"""# 재현 안내

코드 버전 `{code}`, 기준 커밋 `18cd1ff`. 자료 마감 2026-12-22.

## 1. 묶음만으로 대표 수치 다시 계산

```
pip install pandas
python reproduction/recompute.py
```

`data/`의 개별 예측에서 품목별 오차, 이번 달·다음 달 오차, 축산 단기 오차, 돼지 고확신 방향 적중률, 범위 포함률, 실험 판정 수를 다시 계산한다. 보고서의 숫자와 같아야 한다.
가격은 원/kg이고 오차는 |예측/실제 − 1| × 100이다.

## 2. 저장소에서 처음부터 다시 돌리기

원자료(aT, 축평원, 정산정보 등)는 묶음에 없다. `reports/DATA_ACQUISITION.md`의 절차로 받은 뒤 저장소에서 아래를 차례로 돌린다. `R`은 `scripts/research/r3`.

```
pip install -e ".[compare]" && pip install -r docs/research/round3/requirements-r3.txt
export PYTHONPATH=src OMP_NUM_THREADS=1
python R/baseline.py --data-dir data                 # 대표 성능 재현
python R/direction_value.py --data-dir data          # 방향 대 계절 규칙
python R/dataquality.py --data-dir data --settlement <정산정보 폴더>
python R/monthly_mix.py --data-dir data              # 이번 달 추정, 반반 결합 (운영 재구성 약 6분)
python R/official_check.py --data-dir data
python R/livestock_r3.py --data-dir data --new <최근 축산 일별 폴더>
python R/intervals.py --data-dir data --center last
python R/yearahead_r3.py --data-dir data
python R/frost_r3.py --data-dir data
python R/regime_r3.py --data-dir data
python R/cuts_r3.py --data-dir data                  # 다봄 자료가 있어야 함
python R/purchase_r3.py --data-dir data
python R/new_r3.py --data-dir data
python R/stock_r3.py --data-dir data --settlement <정산정보 폴더>
python R/record_r3.py --data-dir data                # experiments_r3.jsonl
python R/bundle_r3.py --results data/processed/research-r3 --out <출력 폴더>
pytest -q
```

스크립트마다 `--help`가 인자를 알려 준다. 인자 이름이 위와 다르면 스크립트의 설명이 맞다.

## 3. 파일

| 파일 | 내용 |
|---|---|
| `environment.json` | 파이썬, 패키지 버전, 테스트 결과, 난수 씨앗 |
| `requirements-r3.txt` | 의존성 버전 |
| `recompute.py` | 평가 지표 산출 스크립트(묶음의 csv만 읽음) |
| `code/` | 3차 계산·판정·기록·실전 이력 코드와 테스트 |
| `data_schema.csv` | data/ 안 csv의 열, 자료형, 예시 |
| `MANIFEST.sha256` | 묶음 안 모든 파일의 SHA-256 |

## 4. 테스트

{tests}
""", encoding="utf-8")


def pack(bundle: Path, name: str) -> Path:
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name not in (name, "MANIFEST.sha256"))
    for p in files:
        if p.suffix in (".md", ".csv", ".json", ".jsonl", ".py", ".txt") and SECRET.search(p.read_text(encoding="utf-8", errors="ignore")):
            raise SystemExit(f"키나 개인정보로 보이는 글자가 있습니다: {p}")
    manifest = bundle / "reproduction/MANIFEST.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle).as_posix()}\n" for p in files), encoding="utf-8")
    target = bundle / name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in [*files, manifest]:
            z.write(p, p.relative_to(bundle).as_posix())
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise SystemExit("압축 파일이 깨졌습니다")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--forecast-2027", type=Path)
    parser.add_argument("--tests", default="테스트 결과를 적지 않았다")
    parser.add_argument("--docs-only", action="store_true", help="평가 문서와 실험 목록만 다시 쓴다")
    args = parser.parse_args()
    (DOCS / "MODEL_EVALUATION.md").write_text(evaluation(args.results), encoding="utf-8")
    (DOCS / "EXPERIMENT_REGISTRY.md").write_text(registry_doc(), encoding="utf-8")
    if args.docs_only:
        return
    code = version()
    for folder in ("reports", "data", "charts", "reproduction"):
        shutil.rmtree(args.out / folder, ignore_errors=True)
    data(args.results, args.out / "data", args.forecast_2027, code)
    print("그림:", charts(args.results, args.out / "charts"))
    shutil.copytree(args.out / "charts", DOCS / "charts", dirs_exist_ok=True)
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    for name in ("FARMPRICE_R3_COMPREHENSIVE_REPORT.md", "BASELINE_CORRECTIONS.md", "RESEARCH_STATE.md", "RESEARCH_PLAN_R3.md", "DATA_ACQUISITION.md",
                 "EXPERIMENT_REGISTRY.md", "MODEL_EVALUATION.md", "LIVE_FORECAST_STATUS.md"):
        if (DOCS / name).exists():  # 묶음에서는 그림이 reports/ 옆의 charts/에 있다
            (args.out / "reports" / name).write_text((DOCS / name).read_text(encoding="utf-8").replace("](charts/", "](../charts/"), encoding="utf-8")
        else:
            print("없음:", name)
    reproduction(args.out / "reproduction", args.out, code, args.tests)
    print("묶음:", pack(args.out, "FARMPRICE_R3_REPORT_BUNDLE.zip"))


if __name__ == "__main__":
    main()
