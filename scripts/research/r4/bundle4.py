"""4차 외부 검토용 묶음: 예측 csv, 그림, 평가 문서, 재계산 스크립트, ZIP과 검증.

    python scripts/research/r4/bundle4.py docs --results out                     # MODEL_EVALUATION, EXPERIMENT_REGISTRY, FEATURE_REGISTRY, 그림
    python scripts/research/r4/bundle4.py pack --results out --out 묶음폴더 --tests "pytest 240개 통과"

가격은 원/kg이다. 이용 조건 때문에 다봄 가격, 정산 원자료, 키는 넣지 않는다.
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
from datetime import timedelta
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import judge4 as J  # noqa: E402
import live as L3  # noqa: E402

ROOT = Path(__file__).parents[3]
DOCS = ROOT / "docs/research/round4"
NAME = "현" + "성"
ZIP = "FARMPRICE_R4_REPORT_BUNDLE.zip"
KO = {"onion": "양파", "garlic": "깐마늘", "clove": "깐마늘", "bulb": "통마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지", "all": "전체"}
GOAL = {"current_month": "이번 달 평균", "next_calendar_month": "다음 달 평균", "month_2": "두 달 뒤 평균", "month_3": "석 달 뒤 평균", "d1": "1일 뒤", "d3": "3일 뒤", "d7": "7일 뒤",
        "d14": "14일 뒤", "d30": "30일 뒤", "avg7": "7일 평균", "avg30": "30일 평균", "month_6": "6개월 뒤", "month_12": "12개월 뒤", "remaining_days": "남은 날 평균"}
SPAN = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "avg7": 7, "avg30": 30}
SECRET = re.compile(r"(serviceKey=\w{8}|sk-[A-Za-z0-9]{16}|gh[pousr]_[A-Za-z0-9]{20}|AKIA[A-Z0-9]{12}|[\w.]+@(?!users\.noreply)[\w-]+\.(com|net|kr))")


def version() -> str:
    return subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def table(d: pd.DataFrame, digits: int = 2) -> str:
    def cell(x):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return ""
        if isinstance(x, (bool, np.bool_)):
            return "예" if x else "아니오"
        if isinstance(x, (float, np.floating)):
            return f"{x:,.{digits}f}"
        return str(x).replace("|", "/")
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1], *("| " + " | ".join(cell(x) for x in r) + " |" for r in d.itertuples(index=False))])


# ------------------------------------------------------------ 예측 csv

def standard(d: pd.DataFrame, model: str, new: str, simple: str, code: str, period) -> pd.DataFrame:
    """지시문 27절의 열. d는 item, made(생성일), cutoff, start, end, actual, oper와 방법의 로그 가격을 가진다."""
    level = lambda c: np.exp(d[c]).round(1) if c in d else np.nan  # noqa: E731
    ape = lambda c: ((np.exp(d[c] - d.actual) - 1).abs() * 100).round(3) if c in d else np.nan  # noqa: E731
    return pd.DataFrame({"품목": d["item"].map(KO), "모델": model, "모델 버전": code, "예측 생성일": d.made, "데이터 마감일": d.cutoff, "목표 시작일": d.start, "목표 종료일": d.end,
                         "실제 가격": level("actual"), "기존 운영 예측가격": level("oper"), "단순 기준 예측가격": level(simple), "신규 모델 예측가격": level(new), "오차율": ape(new),
                         "운영 오차율": ape("oper"), "단순 기준 오차율": ape(simple), "평가 구간": period})


def period_of(year: pd.Series) -> np.ndarray:
    return np.select([year <= 2016, year <= 2021], ["2013~2016 재확인", "2017~2021 선택"], "2022~2026 확인")


def month_frame(m: pd.DataFrame) -> pd.DataFrame:
    cut, goal = pd.PeriodIndex(m.cut, freq="M"), pd.PeriodIndex(m.month, freq="M")
    return m.assign(item=m.series, made=((cut + 1).to_timestamp() + timedelta(days=2)).strftime("%Y-%m-%d"), cutoff=cut.to_timestamp(how="end").strftime("%Y-%m-%d"),
                    start=goal.to_timestamp().strftime("%Y-%m-%d"), end=goal.to_timestamp(how="end").strftime("%Y-%m-%d"), year=goal.year)


def day_frame(d: pd.DataFrame) -> pd.DataFrame:
    day = pd.DatetimeIndex(d.date)
    goal = pd.PeriodIndex(d.goal, freq="M")
    span = d.target.map(SPAN)
    monthly = span.isna().to_numpy()
    ahead = day + pd.to_timedelta(span.fillna(0).to_numpy(), unit="D")
    first = np.where(d.target.str.startswith("avg"), day + pd.Timedelta(days=1), ahead)
    text = lambda x: pd.DatetimeIndex(x).strftime("%Y-%m-%d")  # noqa: E731
    return d.assign(made=text(day), cutoff=text(day), start=np.where(monthly, text(goal.to_timestamp()), text(first)),
                    end=np.where(monthly, text(goal.to_timestamp(how="end")), text(ahead)), year=day.year)


def data(results: Path, out: Path, code: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    save = lambda d, n: d.to_csv(out / f"{n}.csv", index=False, encoding="utf-8-sig")  # noqa: E731
    m = month_frame(pd.read_parquet(results / "monthly4.parquet"))
    m = m[m.year >= 2013]
    extra = ["resid_panel", "fm_mix", "chronos2", "timesfm25", "toto2", "carry", "normal", "last_year"]
    wide = lambda d: pd.DataFrame({f"{c} 예측가격": np.exp(d[c]).round(1) for c in extra})  # noqa: E731
    y = m[m.december & (m.year == pd.PeriodIndex(m.cut, freq="M").year + 1) & (m.year >= 2017)]
    save(pd.concat([standard(y, "resid_panel(탈락)", "resid_panel", "last", code, period_of(y.year)), wide(y)], axis=1), "yearahead_predictions")
    save(pd.concat([standard(m, "resid_panel(탈락)", "resid_panel", "last", code, period_of(m.year)).assign(**{"거리(월)": m.h}), wide(m)], axis=1), "monthly_predictions")

    s = day_frame(pd.read_parquet(results / "short.parquet"))
    s = s[s.year >= 2017]
    save(standard(s, "stack", "stack", "last", code, period_of(s.year)).assign(**{"예측 대상": s.target.map(GOAL), "갱신일": s.refresh, "같은 무게 평균 예측가격": np.exp(s["equal"]).round(1)}),
         "daily_predictions")
    n = pd.read_parquet(results / "now.parquet")
    n = day_frame(n.assign(target="current_month"))
    n = n[n.year >= 2017]
    keep = {"갱신일": n.refresh, "본 조사일": n.seen, "남은 예상 조사일": n.left, "m_last 예측가격": np.exp(n.m_last).round(1)}
    a = standard(n, "now_ridge", "now_ridge", "mtd7", code, period_of(n.year)).assign(**{"예측 대상": "이번 달 평균"}, **keep)
    r = n.assign(actual=n.actual_rest, start=(pd.DatetimeIndex(n.date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")).drop(columns="oper")
    r = r[(r.after > 0) & (r.left > 0)]
    b = standard(r, "ridge(남은 날)", "r_ridge", "r_last", code, period_of(r.year)).assign(**{"예측 대상": "남은 날 평균", **{k: v[r.index] for k, v in keep.items() if k != "m_last 예측가격"}})
    save(pd.concat([a, b]), "remaining_month_predictions")

    u = day_frame(pd.read_parquet(results / "uncertainty.parquet"))
    names = {"item": "품목", "target": "예측 대상", "method": "모델", "interval": "범위 방법", "date": "예측 생성일", "start": "목표 시작일", "end": "목표 종료일"}
    base = u.assign(item=u["item"].map(KO), target=u.target.map(GOAL), date=u.made).rename(columns=names)[list(names.values())]
    levels = {k: np.exp(u[c]).round(1) for k, c in (("기준일 가격", "now"), ("예측 가격", "point"), ("실제 가격", "actual"))}
    side = lambda v: np.where(v.isna(), "", np.where(v.abs() <= np.log(1.03), "보합", np.where(v > 0, "오름", "내림")))  # noqa: E731
    e = u.interval == "empirical"
    save(base.assign(**levels, p10=np.exp(u.p10).round(1), p50=np.exp(u.p50).round(1), p90=np.exp(u.p90).round(1), 평가구간=period_of(u.year))[u.target != "d1"], "interval_predictions")
    save(base.assign(**levels, 오름확률=u.probability_up.round(4), 보합확률=u.probability_flat.round(4), 내림확률=u.probability_down.round(4), 실제방향=side(u.actual - u.now))[e], "direction_predictions")
    one = e & ~u.duplicated(["item", "target", "date", "interval"])
    save(base.assign(오름빈도=u.season_up.round(4), 보합빈도=u.season_flat.round(4), 내림빈도=u.season_down.round(4), 실제방향=side(u.actual - u.now))[one].drop(columns=["모델", "범위 방법"]),
         "seasonal_baseline_predictions")
    v = pd.read_parquet(results / "deviation.parquet")
    v = v[v.p_logit.notna() & (v.month >= "2017")]
    save(pd.DataFrame({"품목": v.series.map(KO), "아는 마지막 달": v.cut, "목표 달": v.month, "거리(월)": v.h, "기준 가격": np.exp(v["last"]).round(1), "실제 가격": np.exp(v.actual).round(1),
                       "계절 규칙 예측가격": np.exp(v.season).round(1), "이탈 후보 예측가격": np.exp(v.gate).round(1), "이탈 확률": v.p_logit.round(4), "계절이 틀림": v.broken,
                       **{c: v[c].round(4) for c in ("now_vs_normal", "chg1", "chg3", "chg12", "vol12", "imports_yoy")}}), "seasonal_deviation_predictions")

    ledger = pd.DataFrame(L3.read(DOCS / "experiments_r4.jsonl"))
    flat = ledger.assign(**{c: ledger[c].map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else x) for c in ledger})
    save(flat, "experiments_r4")
    shutil.copy(DOCS / "experiments_r4.jsonl", out / "experiments_r4.jsonl")
    pick = lambda c, k: ledger[c].map(lambda x: (x or {}).get(k))  # noqa: E731
    save(pd.DataFrame({"experiment_id": ledger.experiment_id, "품목": ledger.commodity.map(KO), "대상": ledger.forecast_horizon, "모델": ledger.algorithm, "기준": ledger.baseline,
                       "건수": ledger.sample_count, "기준 MAPE": pick("baseline_metrics", "MAPE_confirm"), "모델 MAPE": pick("candidate_metrics", "MAPE_confirm"),
                       "개선(%p)": ledger.improvement_pp, "상대 개선": ledger.relative_improvement, "주 후보": pick("candidate_metrics", "primary"), "판정": ledger.decision}
                      ).dropna(subset=["모델 MAPE"]), "model_comparison")
    csv = lambda n: pd.read_csv(results / f"{n}.csv")  # noqa: E731
    save(csv("yearahead_summary"), "baseline_metrics")
    save(csv("horizons"), "candidate_metrics")
    save(csv("large_errors"), "large_error_cases")
    for name in ("passed", "robustness", "surges", "uncertainty", "deviation_judge", "risk", "oracle", "storage_sim", "now_phase", "now_judge", "now_rest_judge", "short_judge", "monthly_judge",
                 "revision_judge", "short_weights", "krei_production_forecasts"):
        save(csv(name), name)
    save(contributions(results), "feature_contributions")
    save(steps(results), "current_month_steps")
    save(pd.read_csv(DOCS / "feature_registry.csv"), "feature_registry")
    save(pd.read_csv(DOCS / "data_inventory.csv"), "data_inventory")
    live = [{**x, "research_round": r} for r, p in (("R3", ROOT / "docs/research/round3/live/forecasts.jsonl"), ("R4", DOCS / "live/forecasts.jsonl")) for x in L3.read(p)]
    save(pd.DataFrame(live), "shadow_forecasts")
    fields = ["forecast_id", "source", "revision", "scored_at", "actual_price", "revised_from", "ape_pct", "direction_hit", "inside_80", "evaluation_version", "prev_hash", "row_hash"]
    save(pd.DataFrame(L3.read(DOCS / "live/scores.jsonl"), columns=fields), "live_evaluations")
    r4 = pd.DataFrame(L3.read(DOCS / "live/forecasts.jsonl"))
    save(r4[r4.model_role != "baseline"].drop(columns=["prev_hash", "row_hash"]), "latest_forecast")
    (out / "MISSING.md").write_text(MISSING, encoding="utf-8")


MISSING = """# 넣지 못한 것과 까닭

| 항목 | 상태 | 까닭 |
|---|---|---|
| `live_evaluations.csv` | 열 이름만 있고 0줄 | 기록한 예측의 정답이 아직 공개되지 않았다. 가장 이른 것이 2026-12-30(7일 뒤 가격), 월평균은 2027-01-03이다 |
| 한우·돼지 일별(1~30일) 4차 예측 | 없음 | 한우 2023~2025년, 돼지 2019-07~2025-01의 일별 경락가가 아직 오지 않았다. 3차 뒤로 새 자료가 없어 다시 채점하지 않았다 |
| 통마늘 일별 예측 | 없음 | 통마늘은 월별 자료만 있다 |
| 일별 원자료, 월보 PDF | 없음 | 원자료는 제공처에서 받아야 한다(`reports/NEW_DATA_SOURCES.md`). 월보에서 뽑은 면적·단수 숫자만 넣었다 |
| 다봄(ekapepia.com) 가격, 정산정보 원자료 | 없음 | 이용 조건상 제3자 제공을 하지 않는다. 4차 계산에는 쓰지 않았다 |
| 도축 마릿수, 돼지고기 재고 | 없음 | 협회의 재배포 조건을 확인하지 못해 원값과 전년 대비 값을 모두 뺐다. `seasonal_deviation_predictions.csv`의 예측에는 쓰였다 |
| 위성 식생지수 | 없음 | 생산량을 완벽히 알아도 2022~2026년 오차가 줄지 않아 시작하지 않았다(보고서 6절) |
| 수출국 선적 통계 | 없음 | 미래의 실제 수입량을 알아도 돼지·한우 오차가 줄지 않아 모으지 않았다(보고서 6절) |
| 시계열 기반 모델의 가중치 | 없음 | 크고 따로 받을 수 있다. 예측값은 `monthly_predictions.csv`에 있다 |
| 민간 저장량(재고) | 없음 | 달마다 공개되는 자료가 없다 |
"""


def contributions(results: Path) -> pd.DataFrame:
    """남은 날 릿지의 표준화 계수(2017~2021년 자료로 한 번 맞춘 설명용 값)와 stack의 2026년 무게."""
    n = pd.read_parquet(results / "now.parquet")
    n = n[n.date.dt.year.between(2017, 2021)].assign(ma3=lambda t: t.r_ma3 - t.now, ma7=lambda t: t.r_ma7 - t.now, ma14=lambda t: t.r_ma14 - t.now, trend=lambda t: t.r_trend - t.now,
                                                     y=lambda t: t.actual_rest - t.now)
    names, rows = ["ma3", "ma7", "ma14", "trend", "usual", "chg7", "chg30", "vs_normal", "share_left"], []
    for item, g in n.groupby("item", sort=False):
        g = g.dropna(subset=["y"])
        x = g[names].fillna(0)
        z = (x - x.mean()) / x.std().replace(0, 1)
        beta = np.linalg.solve(z.T @ z / len(z) + 0.1 * np.eye(len(names)), z.T @ (g.y - g.y.mean()) / len(z))
        rows += [{"model": "now_ridge(남은 날)", "item": item, "input": k, "value": v * 100, "meaning": "입력이 표준편차 1만큼 크면 남은 날 평균이 몇 % 움직이는가"} for k, v in zip(names, beta)]
    w = pd.read_csv(results / "short_weights.csv")
    for r in w[(w.year == 2026) & w.target.isin(["next_calendar_month", "d30"])].to_dict("records"):
        rows += [{"model": f"stack({GOAL[r['target']]})", "item": r["item"], "input": k, "value": r[k] * 100, "meaning": "섞는 무게(%)"} for k in ("oper", "last", "ridge", "lgbm", "season_half")
                 if r[k] == r[k]]
    return pd.DataFrame(rows)


def steps(results: Path) -> pd.DataFrame:
    """이번 달 오차가 어디에서 줄었는가. 첫 단계는 본 날의 합에 남은 날을 운영 값으로 채운 것이다(품종이 하나인 식의 어림)."""
    n = pd.read_parquet(results / "now.parquet").query("refresh")
    n = n[n.date.dt.year.between(*J.CONFIRM)].dropna(subset=["actual", "oper", "mtd7", "m_last", "now_ridge"])
    total = n.seen + n.left
    n["count_days"] = np.log((np.exp(n.m_last) * total - n.left * np.exp(n.now) + n.left * np.exp(n.oper)) / total)
    label = {"oper": "운영 값", "count_days": "본 날 + 운영 값", "mtd7": "본 날 + 7일 평균", "m_last": "본 날 + 최근 가격", "now_ridge": "본 날 + 릿지"}
    return pd.DataFrame([{"item": i, "step": label[c], "n": len(g), "mape": J.ape(g[c], g.actual).mean()} for i, g in n.groupby("item", sort=False) for c in label])


# ------------------------------------------------------------ 그림

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"


def charts(results: Path, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.7, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 10,
                         "figure.dpi": 160, "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "legend.labelcolor": SOFT, "lines.linewidth": 2})
    out.mkdir(parents=True, exist_ok=True)
    csv, made = (lambda n: pd.read_csv(results / f"{n}.csv")), []
    crops = ["onion", "garlic", "apple", "pear"]

    def finish(fig, name, title, note):
        fig.suptitle(title, x=0.01, ha="left", fontsize=13)
        fig.text(0.01, 0.005, note, fontsize=8, color=SOFT)
        fig.tight_layout(rect=(0, 0.035, 1, 0.97))
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        made.append(name)

    def bars(ax, groups, series, colors, fmt="{:.1f}"):
        width = 0.8 / len(series)
        for i, (label, values) in enumerate(series.items()):
            b = ax.bar(np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width, values, width * 0.92, label=label, color=colors[i])
            ax.bar_label(b, [fmt.format(v) if v == v else "" for v in values], fontsize=8, padding=2, color=INK)
        ax.set_xticks(range(len(groups)), groups)
        ax.grid(axis="x", visible=False)

    now, p = csv("now_judge"), csv("yearahead_summary")
    pick = lambda i, m: now[(now["item"] == i) & (now.scope == "refresh") & (now.method == m) & (now.base == "oper")].confirm.iloc[0]  # noqa: E731
    base = lambda i: now[(now["item"] == i) & (now.scope == "refresh") & (now.base == "oper")].confirm_base.iloc[0]  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    bars(ax[0], [KO[c] for c in crops], {"1·2차(운영)": [base(c) for c in crops], "3차(최근 7일로 채움)": [pick(c, "mtd7") for c in crops], "4차(릿지로 채움)": [pick(c, "now_ridge") for c in crops]},
         [SOFT, ORANGE, BLUE])
    ax[0].set_title("이번 달 평균: 단계마다 줄었다")
    ax[0].set_ylabel("MAPE (%)")
    ax[0].legend(fontsize=8)
    ax[1].bar([KO[s] for s in p.series], p.oper, 0.6, color=SOFT)
    ax[1].bar_label(ax[1].containers[0], fmt="%.1f", fontsize=8, padding=2)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_title("12월 초 고정 예측: 1차 뒤로 그대로다")
    finish(fig, "01_error_by_round", "연구 단계별 오차", "왼쪽은 2022~2026년 갱신일, 공식 월평균 기준. 오른쪽은 2017~2026년. 3차와 4차 후보는 모두 채택 전이다.")

    target = {"onion": 18, "bulb": 9, "clove": 7.5, "apple": 13, "pear": 11, "beef": 5.5, "pork": 6.3}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    order = p.sort_values("oper", ascending=False)
    bars(ax, [KO[s] for s in order.series], {"운영": order.oper, "4차 주 후보(탈락)": order.resid_panel, "현재 가격 유지": order["last"]}, [BLUE, ORANGE, "#c2c2c2"])
    for i, s in enumerate(order.series):
        ax.plot([i - 0.42, i + 0.42], [target[s]] * 2, color=INK, lw=1.5, ls=(0, (3, 2)), label="4차 목표" if i == 0 else None)
    ax.set_ylabel("MAPE (%)")
    ax.legend()
    finish(fig, "02_yearahead_by_item", "12월 초 고정 예측은 일곱 품목 모두 목표에 닿지 못했다", "2017~2026년, 품목마다 114~119건.")

    h, days = csv("horizons"), ["d1", "d3", "d7", "d14", "d30"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, s in zip(axes, ("onion", "clove", "apple", "pear")):
        g = h[h.series == s].set_index("horizon").loc[days]
        ax.plot(range(5), g["last"], color="#9c9c9c", marker="o", ms=5, label="현재 가격 유지")
        ax.plot(range(5), g.r4, color=BLUE, marker="o", ms=5, label="4차 stack")
        ax.set_xticks(range(5), ["1", "3", "7", "14", "30"])
        ax.set_title(KO[s])
        ax.set_ylim(0)
        ax.set_xlabel("며칠 뒤")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend(fontsize=8)
    finish(fig, "03_error_by_horizon", "7일 안에서는 현재 가격과 차이가 작고, 30일에서 벌어진다", "2022~2026년 모든 조사일. 세로축은 품목마다 다르다.")

    ph = csv("now_phase")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, s in zip(axes, crops):
        g = ph[ph["item"] == s]
        for c, label, color in (("oper", "운영", "#9c9c9c"), ("mtd7", "3차 방식", ORANGE), ("now_ridge", "4차 릿지", BLUE)):
            ax.plot(range(4), g[c], marker="o", ms=5, color=color, label=label)
        ax.set_xticks(range(4), ["1~10", "11~18", "19~25", "26~31"])
        ax.set_ylim(0)
        ax.set_title(KO[s])
        ax.set_xlabel("예측한 날(일)")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend(fontsize=8)
    finish(fig, "04_error_by_day_of_month", "이번 달 평균: 월초의 오차가 여전히 가장 크다", "2022~2026년 모든 조사일, 공식 월평균 기준. 세로축은 품목마다 다르다.")

    s = pd.read_parquet(results / "short.parquet").query("target == 'next_calendar_month' and refresh")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4))
    for ax, i in zip(axes, ("onion", "pear")):
        g = s[(s["item"] == i) & (s.date >= "2021-12-01")].dropna(subset=["actual", "stack", "oper"]).groupby("goal")[["actual", "oper", "stack"]].first()
        g = np.exp(g).reindex([str(x) for x in pd.period_range("2022-01", "2026-11", freq="M")])
        for c, label, color, ls in (("actual", "실제", INK, "-"), ("oper", "운영", "#9c9c9c", "-"), ("stack", "4차 stack", BLUE, "-")):
            ax.plot(range(len(g)), g[c], color=color, ls=ls, label=label, lw=2 if c != "oper" else 1.5)
        ax.set_xticks(range(0, len(g), 6), g.index[::6])
        ax.set_title(KO[i])
        ax.set_ylabel("원/kg")
        ax.legend(fontsize=8, ncol=3)
    finish(fig, "05_actual_vs_predicted", "다음 달 평균: 실제와 예측(전달 첫 갱신일에 낸 값)", "배 8월은 조사 품종이 달라 빈칸이다. 크게 움직이는 달은 두 예측 모두 뒤따라간다.")

    v = csv("deviation_judge").query("method == 'gate'")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    order = ["pork", "apple", "bulb", "pear", "onion", "beef", "clove"]
    for y, i in enumerate(order[::-1]):
        a, b = (v[(v.series == i) & (v.period == q)].auc.iloc[0] for q in ("2017~2021", "2022~2026"))
        ax.plot([a, b], [y, y], color="#c2c2c2", zorder=1)
        ax.scatter([a], [y], s=60, color=ORANGE, label="2017~2021" if y == 0 else None, zorder=2)
        ax.scatter([b], [y], s=60, color=BLUE, label="2022~2026" if y == 0 else None, zorder=2)
    ax.axvline(0.5, color=INK, lw=1, ls=(0, (3, 2)))
    ax.text(0.502, 6.35, "동전 던지기", fontsize=8, color=SOFT)
    ax.set_yticks(range(7), [KO[i] for i in order[::-1]])
    ax.set_xlabel("계절 규칙이 틀릴 때를 가려내는 능력(AUC)")
    ax.legend(loc="lower right")
    finish(fig, "06_seasonal_deviation", "계절 이탈은 돼지와 사과에서만 두 기간 모두 어느 정도 보인다", "1~3개월 뒤 방향. 가격 오차는 어느 품목도 운영보다 낮아지지 않았다.")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    c = s[s.date.dt.year.between(*J.CONFIRM)].dropna(subset=["actual", "stack", "oper", "last"])
    top = lambda i, m: J.metrics(c[c["item"] == i][m], c[c["item"] == i].actual)["top10_mape"]  # noqa: E731
    bars(ax, [KO[i] for i in crops], {"운영": [top(i, "oper") for i in crops], "현재 가격 유지": [top(i, "last") for i in crops], "4차 stack": [top(i, "stack") for i in crops]}, ["#9c9c9c", ORANGE, BLUE])
    ax.set_ylabel("가장 크게 틀린 10%의 평균 오차 (%)")
    ax.legend()
    finish(fig, "07_large_errors", "다음 달 예측에서 가장 크게 틀린 10%", "2022~2026년 갱신일. 배는 해마다 고르지 않아 탈락했다.")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    models = {"oper": ("운영", INK), "resid_panel": ("함께 배운 월 모델", ORANGE), "chronos2": ("Chronos-2", BLUE), "timesfm25": ("TimesFM 2.5", AQUA), "toto2": ("Toto 2.0", YELLOW)}
    for j, (k, (label, color)) in enumerate(models.items()):
        ax.scatter(p[k], np.arange(len(p)) + (j - 2) * 0.13, s=70, color=color, label=label, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(p)), [KO[i] for i in p.series])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("12월 초 고정 예측 MAPE (%)")
    ax.legend(fontsize=9)
    finish(fig, "08_models", "어떤 단독 모델도 운영을 고르게 이기지 못했다", "2017~2026년. 시계열 기반 모델 셋은 월 가격만 받았다.")

    k = contributions(results)
    label = {"ma3": "3번 평균과의 차이", "ma7": "7일 평균과의 차이", "ma14": "14일 평균과의 차이", "trend": "최근 추세", "usual": "지난 5년 같은 때", "chg7": "7일 변화", "chg30": "30일 변화",
             "vs_normal": "평년 대비", "share_left": "남은 날 비율"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    g = k[(k["item"] == "onion") & k.model.str.startswith("now")]
    axes[0].barh([label[x] for x in g.input][::-1], g.value[::-1], 0.6, color=BLUE)
    axes[0].axvline(0, color="#c2c2c2", lw=1)
    axes[0].grid(axis="y", visible=False)
    axes[0].set_title("양파 남은 날 릿지: 표준편차 1당 움직임(%)")
    q = k[k.model == "stack(다음 달 평균)"].pivot(index="item", columns="input", values="value").loc[crops[::-1]]
    left = np.zeros(4)
    for c_, name, color in zip(("oper", "last", "ridge", "lgbm", "season_half"), ("운영", "현재 가격", "릿지", "LightGBM", "계절 절반"), (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)):
        axes[1].barh(range(4), q[c_], 0.6, left=left, color=color, label=name, edgecolor="white", linewidth=1.5)
        for y_, (a, b) in enumerate(zip(left, q[c_])):
            if b >= 9:
                axes[1].text(a + b / 2, y_, f"{b:.0f}", ha="center", va="center", fontsize=8, color=INK if color in (YELLOW, MAGENTA, AQUA) else "white")
        left += q[c_].to_numpy()
    axes[1].set_yticks(range(4), [KO[i] for i in q.index])
    axes[1].grid(axis="y", visible=False)
    axes[1].set_title("다음 달 stack의 2026년 무게(%)")
    axes[1].legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08), columnspacing=0.9, handlelength=1)
    finish(fig, "09_contributions", "무엇이 예측을 움직이는가", "왼쪽은 2017~2021년 자료로 맞춘 설명용 계수다.")

    t = steps(results).pivot(index="item", columns="step", values="mape").loc[crops]
    order = ["운영 값", "본 날 + 운영 값", "본 날 + 7일 평균", "본 날 + 최근 가격", "본 날 + 릿지"]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.8), sharey=True)
    for ax, i in zip(axes, crops):
        b = ax.barh(range(5), t.loc[i, order][::-1], 0.6, color=[BLUE, "#84b9f3", "#84b9f3", "#84b9f3", "#9c9c9c"])
        ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
        ax.set_yticks(range(5), order[::-1])
        ax.set_xlim(0, t.loc[i].max() * 1.22)
        ax.grid(axis="y", visible=False)
        ax.set_title(KO[i])
        ax.set_xlabel("MAPE (%)")
    finish(fig, "10_current_month_steps", "이번 달 개선의 대부분은 이미 본 날을 제대로 더한 데서 나왔다", "2022~2026년 갱신일. 가로축은 품목마다 다르다.")
    return made


# ------------------------------------------------------------ 평가 문서

def docs(results: Path) -> None:
    csv = lambda n: pd.read_csv(results / f"{n}.csv")  # noqa: E731
    ko = lambda d: d.assign(**{c: d[c].map(lambda x: KO.get(x, x)) for c in ("item", "series") if c in d}, **({"target": d.target.map(lambda x: GOAL.get(x, x))} if "target" in d else {}))  # noqa: E731

    def judged(t, extra=()):
        t = ko(t)[[*extra, "method", "base", "n", "select_base", "select", "confirm_base", "confirm", "relative_gain", "better_years", "years", "ci_low", "ci_high", "dm_p", "decision", "why"]].copy()
        t["relative_gain"] *= 100
        t["해"] = t.better_years.astype(int).astype(str) + "/" + t.years.astype(int).astype(str)
        t = t.drop(columns=["better_years", "years"])
        name = {"item": "품목", "series": "품목", "target": "대상", "method": "방법", "base": "기준", "n": "건수", "select_base": "기준 17~21", "select": "후보 17~21", "confirm_base": "기준 22~26",
                "confirm": "후보 22~26", "relative_gain": "상대 개선(%)", "ci_low": "구간 아래", "ci_high": "구간 위", "dm_p": "DM p", "decision": "판정", "why": "탈락 까닭"}
        return table(t.rename(columns=name))

    now, rest, short, month, rev = (csv(n) for n in ("now_judge", "now_rest_judge", "short_judge", "monthly_judge", "revision_judge"))
    unc = csv("uncertainty")
    unc = ko(unc[(unc.period == "2022~2026") & (unc.interval == "empirical")])
    dev = ko(csv("deviation_judge"))
    parts = ["# 모델 평가 (4차)\n", "이 문서는 `scripts/research/r4/bundle4.py docs`가 결과 csv에서 만든다. 손으로 고치지 않는다. 오차는 MAPE(%), 구간은 후보 − 기준(%p)의 목표 달 블록 부트스트랩 90% 구간이다.\n",
             "## 1. 기준을 넘은 주 후보와 근거의 강도\n", "강도는 계획에 없던 세 가지 잣대(Holm 0.1, 가장 좋은 한 해 빼기, 다른 날짜 집합)를 모두 넘으면 강함, 둘이면 중간, 하나 이하면 약함이다. 판정에는 쓰지 않았다.\n",
             table(ko(csv("passed")).rename(columns={"item": "품목", "target": "대상", "method": "방법", "base": "기준", "base_mape": "기준 오차", "mape": "후보 오차", "holm_p": "Holm p", "decision": "판정", "strength": "강도"})),
             "\n## 2. 이번 달 평균 (R4-NOW, 갱신일)\n", judged(now[now.scope == "refresh"], ["item"]), "\n## 3. 남은 날 평균 (갱신일)\n", judged(rest[rest.scope == "refresh"], ["item"]),
             "\n## 4. 월초·월중·월말 (2022~2026, 모든 조사일)\n", table(ko(csv("now_phase"))[["item", "part", "n", "oper", "mtd7", "m_last", "now_ridge", "rest_last", "rest_ma7", "rest_ridge"]].rename(
                 columns={"item": "품목", "part": "예측한 날", "n": "건수", "oper": "운영", "rest_last": "남은 날: 최근 가격", "rest_ma7": "남은 날: 7일 평균", "rest_ridge": "남은 날: 릿지"})),
             "\n## 5. 다음 달~석 달, 7·30일 (R4-SHORT, 주 후보 stack)\n", judged(short[(short.bundle == "R4-SHORT") & short.primary], ["item", "target"]),
             "\n같은 특징과 같은 릿지로 견준 목표 변수와 혼합 주기(다음 달, 갱신일, 운영 대비):\n",
             judged(short[(short.bundle == "R4-SHORT") & (short.target == "next_calendar_month") & (short.scope == "refresh") & (short.base == "oper") & ~short.primary], ["item"]),
             "\n## 6. 도시 사이 전이 (R4-SPACE)\n", judged(short[short.bundle == "R4-SPACE"], ["item", "target"]), "\n## 7. 월 모델 (R4-PANEL, R4-FM, R4-STORE)\n", judged(month, ["bundle", "series"]),
             "\n## 8. 월보 생산 전망 (R4-REV)\n", judged(rev, ["series", "scope"]), "\n## 9. 계절 이탈 (R4-DEV)\n",
             table(dev[["series", "period", "method", "n", "season_wrong", "fired", "precision", "recall", "fixed_share", "spoiled_share", "hit_rule", "hit", "bss", "brier_gain_low", "brier_gain_high", "auc", "mape_season",
                        "mape", "mape_oper"]].rename(columns={"series": "품목", "period": "기간", "method": "방법", "n": "건수", "season_wrong": "계절이 틀림", "fired": "고친 수", "precision": "정밀도", "recall": "재현율",
                                                               "fixed_share": "틀린 것 중 고침", "spoiled_share": "맞은 것 중 망침", "hit_rule": "계절 적중", "hit": "후보 적중", "bss": "BSS", "auc": "AUC",
                                                               "brier_gain_low": "Brier 이득 아래", "brier_gain_high": "Brier 이득 위", "mape_season": "계절 MAPE", "mape": "후보 MAPE", "mape_oper": "운영 MAPE"}), 3),
             "\n## 10. 수입·도축을 미리 알 때의 상한 (R4-ORACLE)\n", table(ko(csv("oracle"))), "\n## 11. 크게 틀릴 위험 (R4-RISK)\n", table(ko(csv("risk")), 3), "\n## 12. 저장 모의실험\n", table(csv("storage_sim"), 3),
             "\n## 13. 예측 범위와 방향 확률 (2022~2026)\n", table(unc.drop(columns=["period", "interval", "pinball10", "pinball50", "pinball90"])), "\n## 14. 강건성\n", table(ko(csv("robustness"))),
             "\n## 15. 급변했을 때\n", table(ko(csv("surges")))]
    (DOCS / "MODEL_EVALUATION.md").write_text("\n".join(parts) + "\n", encoding="utf-8")

    d = pd.DataFrame(L3.read(DOCS / "experiments_r4.jsonl"))
    d["bundle"] = d.experiment_id.str.split("-").str[:2].str.join("-")
    count = d.pivot_table(index="bundle", columns="decision", values="experiment_id", aggfunc="count", fill_value=0)
    count["합계"] = count.sum(axis=1)
    count.loc["합계"] = count.sum()
    hyp = d.groupby("bundle")[["hypothesis", "feature_set"]].first().reset_index().rename(columns={"bundle": "묶음", "hypothesis": "가설", "feature_set": "쓴 정보"})
    why = d[d.decision == "REJECTED"].failure_reason.fillna("(적지 않음)").str.split("; ").explode().value_counts().head(15).rename_axis("탈락 까닭").reset_index(name="줄 수")
    (DOCS / "EXPERIMENT_REGISTRY.md").write_text("\n".join([
        "# 실험 목록 (4차)\n", f"[experiments_r4.jsonl](experiments_r4.jsonl) {len(d):,}줄. 한 줄이 품목 × 대상 × 방법 × 기준 한 조합이다. 줄 수는 독립된 실험의 수가 아니다. 사전에 적은 가설 묶음은 10개, 분석은 3개다.\n",
        "실패한 조합도 모두 적었다. 주 후보가 아닌 방법은 기준을 넘어도 `EXPERIMENTAL`로만 적는다.\n", "## 묶음별 판정(줄 수)\n", table(count.reset_index().rename(columns={"bundle": "묶음"}), 0), "\n## 가설과 쓴 정보\n",
        table(hyp), "\n## 탈락 까닭\n", table(why, 0), "\n칸은 3차의 27개에 `holm_p`, `bh_q`, `robustness`를 더했다.\n"]), encoding="utf-8")
    f = pd.read_csv(DOCS / "feature_registry.csv")
    (DOCS / "FEATURE_REGISTRY.md").write_text("# 특징 목록 (4차)\n\n원본은 [feature_registry.csv](feature_registry.csv)다. '아는 때'는 예측에 쓸 수 있게 되는 때다.\n\n" + table(f) + "\n", encoding="utf-8")
    print("그림:", charts(results, DOCS / "charts"))


# ------------------------------------------------------------ 재현과 ZIP

RECOMPUTE = '''"""묶음의 csv만으로 보고서의 대표 수치를 다시 계산하고 expected.json과 견준다.

    python reproduction/recompute.py        # 묶음 폴더에서. pandas만 있으면 된다. 다르면 끝 코드가 1이다
"""
import json
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).parents[1] / "data"
read = lambda n: pd.read_csv(D / f"{n}.csv", low_memory=False)
ape = lambda d, c: float(((d[c] / d["실제 가격"] - 1).abs() * 100).mean())
OPER, SIMPLE, NEW = "기존 운영 예측가격", "단순 기준 예측가격", "신규 모델 예측가격"
out = {}
y = read("yearahead_predictions").dropna(subset=["실제 가격", OPER])
out["12월 초 고정"] = {i: {"n": len(g), "운영": round(ape(g, OPER), 2), "신규": round(ape(g, NEW), 2)} for i, g in y.groupby("품목")}
m = read("remaining_month_predictions")
m = m[(m["예측 대상"] == "이번 달 평균") & m["갱신일"] & (m["평가 구간"] == "2022~2026 확인")].dropna(subset=["실제 가격", OPER, SIMPLE, NEW])
out["이번 달"] = {i: {"n": len(g), "운영": round(ape(g, OPER), 2), "3차 방식": round(ape(g, SIMPLE), 2), "신규": round(ape(g, NEW), 2)} for i, g in m.groupby("품목")}
s = read("daily_predictions")
s = s[s["평가 구간"] == "2022~2026 확인"].dropna(subset=["실제 가격", SIMPLE, NEW])
n = s[(s["예측 대상"] == "다음 달 평균") & s["갱신일"]].dropna(subset=[OPER])
out["다음 달"] = {i: {"n": len(g), "운영": round(ape(g, OPER), 2), "현재 가격": round(ape(g, SIMPLE), 2), "신규": round(ape(g, NEW), 2)} for i, g in n.groupby("품목")}
for t in ("7일 뒤", "30일 뒤", "30일 평균"):
    out[t] = {i: {"n": len(g), "현재 가격": round(ape(g, SIMPLE), 2), "신규": round(ape(g, NEW), 2)} for i, g in s[s["예측 대상"] == t].groupby("품목")}
b = read("interval_predictions")
b = b[(b["평가구간"] == "2022~2026 확인") & (b["범위 방법"] == "empirical") & (b["모델"] == "stack") & (b["예측 대상"] == "다음 달 평균")].dropna(subset=["실제 가격"])
out["다음 달 80% 범위 포함률"] = {i: round(float(((g["실제 가격"] >= g.p10) & (g["실제 가격"] <= g.p90)).mean() * 100), 1) for i, g in b.groupby("품목")}
e = read("experiments_r4")
out["실험 기록"] = {"줄": len(e), "겹친 번호": int(e.experiment_id.duplicated().sum()), "판정": e.decision.value_counts().sort_index().to_dict()}
text = json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True)
path = Path(__file__).with_name("expected.json")
if "--write" in sys.argv:
    path.write_text(text + "\\n", encoding="utf-8")
print(text)
same = path.exists() and json.loads(path.read_text(encoding="utf-8")) == json.loads(text)
print("expected.json과 같음" if same else "expected.json과 다름")
sys.exit(0 if same else 1)
'''


def reproduction(out: Path, bundle: Path, code: str, tests: str) -> None:
    folder = out / "source"
    folder.mkdir(parents=True, exist_ok=True)
    for r in ("r2", "r3", "r4"):
        (folder / r).mkdir(exist_ok=True)
        used = ("daily.py", "judge.py", "short_term.py", "krei_reports.py", "fetch_krei.py") if r == "r2" else ("judge3.py", "livestock_r3.py", "monthly_mix.py", "operational.py", "live.py", "periods.py", "registry.py") if r == "r3" else None
        for path in sorted((ROOT / "scripts/research" / r).glob("*.py")):
            if used is None or path.name in used:
                shutil.copy(path, folder / r / path.name)
    shutil.copy(ROOT / "scripts/research/r4/report4_text.md", folder / "r4")
    shutil.copytree(ROOT / "src/farmprice/model", folder / "production_model", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "tests/test_research_r4.py", folder / "test_research_r4.py")
    base = (ROOT / "docs/research/round3/requirements-r3.txt").read_text(encoding="utf-8")
    (out / "requirements.txt").write_text(base + "".join(x + "\n" for x in (DOCS / "requirements-r4.txt").read_text(encoding="utf-8").splitlines() if not x.startswith("-r")), encoding="utf-8")
    (out / "recompute.py").write_text(RECOMPUTE, encoding="utf-8")
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "code_version": code, "data_cutoff": {"daily": "2026-12-22", "monthly": "2026-11"},
           "packages": {p: metadata.version(p) for p in ("pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "holidays", "pyarrow", "matplotlib", "pymupdf")},
           "foundation_models": {"amazon/chronos-2": "chronos-forecasting 3.0.0", "google/timesfm-2.5-200m-pytorch": "timesfm 3.0.2", "Datadog/Toto-2.0-313m": "toto-2 2.0.0"},
           "tests": tests, "random_seeds": "부트스트랩, LightGBM, 모의실험 모두 0"}
    (out / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    schema = []
    for path in sorted((bundle / "data").glob("*.csv")):
        d = pd.read_csv(path, low_memory=False)
        schema += [{"file": path.name, "rows": len(d), "column": c, "dtype": str(d[c].dtype), "missing": int(d[c].isna().sum()),
                    "example": "" if d[c].dropna().empty else str(d[c].dropna().iloc[0])[:60]} for c in d.columns]
    pd.DataFrame(schema).to_csv(out / "data_schema.csv", index=False, encoding="utf-8-sig")
    (out / "README.md").write_text(README.format(code=code, tests=tests), encoding="utf-8")


README = """# 재현 안내

코드 버전 `{code}`. 자료 마감은 일별 2026-12-22, 월별 2026-11이다. 테스트: {tests}.

## 1. 묶음만으로 대표 수치 다시 계산

```
pip install pandas
python reproduction/recompute.py
```

`data/`의 개별 예측으로 품목별 오차, 범위 포함률, 실험 기록 수를 다시 계산해 `expected.json`과 견준다. 가격은 0.1원에서 반올림했고 오차는 |예측 ÷ 실제 − 1| × 100이다.

## 2. 저장소에서 처음부터

원자료는 묶음에 없다. `reports/NEW_DATA_SOURCES.md`의 제공처에서 받은 뒤 저장소에서 차례로 돌린다. `R`은 `scripts/research/r4`, 괄호는 걸린 시간이다.

```
pip install -e . -r docs/research/round4/requirements-r4.txt
python R/base_monthly.py --data-dir data --out out --series-only
python R/fm.py --series out/monthly_series.parquet --out out      # 따로 만든 환경. CPU로 셋 합쳐 약 12분
python R/base_monthly.py --data-dir data --out out                # 운영 월 예측 재구성(1분)
python R/now.py --data-dir data --out out                         # 이번 달(1분)
python R/short.py --data-dir data --out out                       # 다음 달, 7·30일(1분)
python R/uncertainty.py --out out                                 # 범위와 방향 확률(1분)
python R/monthly4.py --data-dir data --out out                    # 월 모델, 이탈, 상한, 위험(약 6분)
python scripts/research/r2/fetch_krei.py --help                   # 농업관측 월보 받기
python R/revision.py extract --reports krei --out out
python R/revision.py score --data-dir data --out out
python R/storage_sim.py --out out
python R/collect4.py --out out                                    # 실험 기록과 요약
python R/bundle4.py docs --results out
python R/report4.py --results out                                 # 통합 보고서
python R/live4.py snapshot --data-dir data --out out              # 실전 기록
python R/live4.py score --data-dir data
pytest -q tests/test_research_r4.py
```

## 3. 파일

| 파일 | 내용 |
|---|---|
| `recompute.py`, `expected.json` | 평가 지표 재계산과 기대값 |
| `source/` | 4차 코드, 불러 쓰는 2·3차 코드, 운영 모델 코드, 시험 |
| `data_schema.csv` | `data/`의 열, 자료형, 행 수, 빈칸 수 |
| `environment.json`, `requirements.txt` | 환경과 버전 |
| `MANIFEST.sha256` | 묶음 안 모든 파일의 SHA-256 |
"""


def verify(target: Path, folder: Path) -> list[str]:
    """ZIP을 새 폴더에 풀어 해시, 재계산, 실험 번호, 겹친 예측, 보고서 숫자를 확인한다."""
    import tempfile

    done = []
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise SystemExit("압축 파일이 깨졌습니다")
            z.extractall(tmp)
        root = Path(tmp)
        lines = (root / "reproduction/MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        for line in lines:
            digest, name = line.split("  ", 1)
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"해시가 다릅니다: {name}")
        done.append(f"압축과 해시: 파일 {len(lines)}개 일치")
        run = subprocess.run([sys.executable, str(root / "reproduction/recompute.py")], capture_output=True, text=True, check=False)
        if run.returncode:
            raise SystemExit("재계산 결과가 다릅니다\n" + run.stdout[-500:] + run.stderr[-500:])
        done.append("재계산 스크립트: 기대값과 같음")
        for script in ("now", "short", "monthly4", "live4"):  # 묶음 안의 코드만으로 불러와지는가(farmprice 패키지는 설치돼 있어야 한다)
            subprocess.run([sys.executable, str(root / f"reproduction/source/r4/{script}.py"), "--help"], capture_output=True, check=True)
        done.append("묶음 안의 주요 스크립트: 불러오기 됨")
        keys = {"yearahead_predictions": ["품목", "데이터 마감일", "목표 시작일"], "monthly_predictions": ["품목", "데이터 마감일", "목표 시작일"], "daily_predictions": ["품목", "예측 생성일", "예측 대상"],
                "remaining_month_predictions": ["품목", "예측 생성일", "예측 대상"], "direction_predictions": ["품목", "예측 생성일", "예측 대상", "모델"],
                "seasonal_baseline_predictions": ["품목", "예측 생성일", "예측 대상"], "seasonal_deviation_predictions": ["품목", "아는 마지막 달", "목표 달"],
                "interval_predictions": ["품목", "예측 생성일", "예측 대상", "모델", "범위 방법"], "experiments_r4": ["experiment_id"], "shadow_forecasts": ["forecast_id"], "latest_forecast": ["forecast_id"]}
        for name, key in keys.items():
            d = pd.read_csv(root / f"data/{name}.csv", low_memory=False)
            if d.empty or d.duplicated(key).any():
                raise SystemExit(f"{name}: 비었거나 겹친 줄 {int(d.duplicated(key).sum())}개")
            done.append(f"{name}: {len(d):,}줄, 겹침 0")
        expected = json.loads((root / "reproduction/expected.json").read_text(encoding="utf-8"))
        report = (root / "reports/FARMPRICE_R4_COMPREHENSIVE_REPORT.md").read_text(encoding="utf-8")
        numbers = {f"{v:.2f}" for part in ("12월 초 고정", "이번 달", "다음 달", "30일 뒤") for g in expected[part].values() for k, v in g.items() if k != "n"}
        # 묶음의 가격은 0.1원에서 반올림해 0.01이 다를 수 있다
        absent = sorted(x for x in numbers if not any(f"{float(x) + d:.2f}" in report for d in (0, 0.01, -0.01)))
        if absent:
            raise SystemExit(f"보고서에 없는 대표 수치: {absent}")
        done.append(f"보고서 대표 수치 {len(numbers)}개가 csv 재계산과 같음(반올림 0.01 안)")
        for link in set(re.findall(r"\]\((\.\./charts/[^)]+)\)", report)):
            if not (root / "reports" / link).resolve().exists():
                raise SystemExit(f"그림이 없습니다: {link}")
    return done


def pack(results: Path, bundle: Path, tests: str) -> None:
    code = version()
    for folder in ("reports", "data", "charts", "reproduction"):
        shutil.rmtree(bundle / folder, ignore_errors=True)
    data(results, bundle / "data", code)
    shutil.copytree(DOCS / "charts", bundle / "charts")
    (bundle / "reports").mkdir(parents=True)
    for path in sorted(DOCS.glob("*.md")):  # 묶음에서는 그림이 reports/ 옆의 charts/에 있다
        (bundle / "reports" / path.name).write_text(path.read_text(encoding="utf-8").replace("](charts/", "](../charts/"), encoding="utf-8")
    reproduction(bundle / "reproduction", bundle, code, tests)
    for path in (p for p in bundle.rglob("*") if p.suffix in (".md", ".py")):  # 외부에 주는 묶음에는 이름을 넣지 않는다
        if NAME in (body := path.read_text(encoding="utf-8")):
            path.write_text(body.replace(NAME, "의뢰인"), encoding="utf-8")
    subprocess.run([sys.executable, str(bundle / "reproduction/recompute.py"), "--write"], check=True, capture_output=True)
    files = sorted(p for f in ("reports", "data", "charts", "reproduction") for p in (bundle / f).rglob("*") if p.is_file())
    for p in files:
        if p.suffix != ".png" and (m := SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))):
            raise SystemExit(f"키나 개인정보로 보이는 글자가 있습니다: {p} {m[0][:12]}")
    manifest = bundle / "reproduction/MANIFEST.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle).as_posix()}\n" for p in files), encoding="utf-8")
    with zipfile.ZipFile(bundle / ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in [*files, manifest]:
            z.write(p, p.relative_to(bundle).as_posix())
    print("\n".join(verify(bundle / ZIP, bundle)), f"\n{ZIP} {(bundle / ZIP).stat().st_size / 1e6:.1f}MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("docs", "pack"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tests", default="적지 않음")
    args = parser.parse_args()
    if args.command == "docs":
        return docs(args.results)
    return pack(args.results, args.out, args.tests)


if __name__ == "__main__":
    main()
