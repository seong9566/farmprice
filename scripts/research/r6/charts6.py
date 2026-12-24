"""6차 보고서 그림. 결과 파일만 읽는다.

    python scripts/research/r6/charts6.py --out out/r6 --to docs/research/round6/charts     # koreanize-matplotlib(나눔고딕) 필요
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00a884", "#9c9c9c", "#191919", "#666666", "#ececec"
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
for font in (Path(importlib.util.find_spec("koreanize_matplotlib").origin).parent / "fonts").glob("NanumGothic*.ttf"):  # 묶음의 글꼴만 쓴다(파이썬 3.12부터 import는 안 됨)
    font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
                     "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 10, "figure.dpi": 160, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, to: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(to / f"{name}.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    o, to = args.out, args.to
    to.mkdir(parents=True, exist_ok=True)
    v, vs = pd.read_csv(o / "verdicts.csv"), pd.read_csv(o / "versus.csv")
    a = v[(v.bundle == "ADAPT") & (v.method == "adapt_smooth")].set_index("item")
    s = vs[(vs.period == "판정") & (vs.method == "adapt_smooth")].set_index("item")
    items = ["onion", "clove", "apple", "pear", "beef", "pork"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(items))
    for i, (name, y, c) in enumerate((("운영", a.base_mape, GRAY), ("마지막 가격 절반 보정", s.b, ORANGE), ("6차 적응형", a.mape, BLUE))):
        b = ax.bar(x + (i - 1) * 0.27, y[items], 0.25, color=c, label=name)
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=SOFT, padding=2)
    ax.set_xticks(x, [KO[i] for i in items])
    ax.set(title="다음 달 평균 오차: 적응형과 단순한 보정이 거의 같다", ylabel="평균 오차율(%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save(fig, to, "01_next_month")

    d = pd.concat([pd.read_csv(o / "asof_day_main.csv").query("period == '2017-2021'").assign(t="2017~2021년"), pd.read_csv(o / "asof_day_holdout.csv").query("period == '2022~'").assign(t="2022~2026년(새 구간 포함)")])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (t, g) in zip(axes, d[d["item"] == "pork"].groupby("t"), strict=True):
        for c, k, n in ((GRAY, "oper", "운영"), (AQUA, "ma7", "최근 7일 평균"), (ORANGE, "S_last", "마지막 가격 절반 보정"), (BLUE, "adapt_smooth", "6차 적응형")):
            ax.plot(g.on, g[k], color=c, lw=2, label=n)
        ax.set(title=t, xlabel="예측한 날(일)", ylim=(0, None))
    axes[0].set_ylabel("다음 달 평균 오차율(%)")
    axes[0].legend(fontsize=8, loc="lower left")
    save(fig, to, "02_pork_by_day")

    h = pd.read_csv(o / "holdout_scores.csv").query("k == 1 and sample == 'all'")
    names = {"adapt_smooth": "적응형", "fixed_share": "Fixed Share", "shock2": "충격 분해", "S_last": "마지막 가격 절반", "mtd_05": "5차 당월 보정"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, sharex=True)
    for ax, (item, t) in zip(axes, (("pork", "돼지 30달: 구간이 0을 넘는다"), ("beef", "한우 34달(정의가 다름, 참고)")), strict=True):
        q = h[h["item"] == item].set_index("method").loc[list(names)[::-1]]
        y = np.arange(len(q))
        ax.hlines(y, -q.ci_high, -q.ci_low, color=BLUE, lw=2)
        ax.plot(q.gain_pp, y, "o", color=BLUE)
        ax.axvline(0, color=SOFT, lw=1)
        ax.set_yticks(y, [names[m] for m in q.index])
        ax.set(title=t, xlabel="운영보다 줄어든 오차(%p), 가로선은 90% 구간")
        ax.grid(axis="x", color=GRID)
    save(fig, to, "03_new_period")

    c = pd.read_csv(o / "calibration.csv").query("center == 'oper' and level == 0.8 and period == '2022.08~' and item == 'beef'").sort_values("coverage")
    ko = {"fixed": "고정 폭(5차)", "rolling24": "최근 24달", "recency": "최근 가중", "aci": "ACI", "scaled": "변동성 척도", "aci_scaled": "주 후보: 변동성+ACI", "season_asym": "계절 비대칭", "cqr": "CQR", "hier_scaled": "한우·돼지 함께"}
    fig, ax = plt.subplots(figsize=(8, 4))
    b = ax.barh([ko[m] for m in c.method], c.coverage, color=[ORANGE if m == "aci_scaled" else GRAY if m == "fixed" else BLUE for m in c.method], height=0.65)
    ax.bar_label(b, [f"{q:.0f}%  (구간 점수 {z:.1f})" for q, z in zip(c.coverage, c.interval_score, strict=True)], fontsize=8, padding=3)
    ax.axvspan(75, 85, color=AQUA, alpha=0.15, lw=0)
    ax.set(title="한우 다음 달 80% 범위의 실제 포함률(2022-08 이후)", xlabel="포함률(%). 초록 띠가 목표 75~85%", xlim=(0, 105))
    ax.grid(axis="x", color=GRID)
    save(fig, to, "04_beef_interval")

    p = pd.read_csv(o / "purchase_simulations.csv").query("strategy == '11 6차 적응형 기반' and period in ('전체', '2022.08~')")
    fig, ax = plt.subplots(figsize=(8, 4))
    lab, y = [], 0
    for (item, sc), g in p.groupby(["item", "scenario"]):
        for (_, r), col, dy in zip(g.sort_values("period").iterrows(), (ORANGE, BLUE), (-0.13, 0.13), strict=True):
            ax.hlines(y + dy, r.vs_oper_low, r.vs_oper_high, color=col, lw=2)
            ax.plot(r.saving_vs_oper_pct, y + dy, "o", color=col, label={"전체": "2013~2026년", "2022.08~": "2022-08 이후"}[r.period] if y == 0 else None)
        lab.append(f"{KO[item]} {sc}")
        y += 1
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(range(y), lab)
    ax.set(title="운영 예측 대신 6차 예측으로 샀을 때 준 비용(가상 가게)", xlabel="절감률(%), 0보다 크면 더 쌈. 가로선은 90% 구간")
    ax.grid(axis="x", color=GRID)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    save(fig, to, "05_purchase")

    q = pd.read_csv(o / "shock_params_holdout.csv").query("kind == 'shock2'")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, item in zip(axes, ("pork", "beef"), strict=True):
        g = q[q["item"] == item]
        ax.plot(g.year, g.half_life_slow, "o-", color=BLUE, label="오래가는 충격")
        ax.plot(g.year, g.half_life_fast, "o-", color=ORANGE, label="잠깐의 충격")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.set(title=f"{KO[item]}: 해마다 다시 잰 반감기", xlabel="배운 해")
    axes[0].set_ylabel("반감기(거래일, 로그 눈금)")
    axes[0].legend()
    save(fig, to, "06_half_life")

    z = v[(v.bundle == "LONG")].set_index("item")
    items = ["onion", "bulb", "clove", "apple", "pear", "beef", "pork"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(items))
    for i, (n, col, c) in enumerate((("운영", "base_mape", GRAY), ("6차 level_shape", "mape", BLUE))):
        ax.bar_label(ax.bar(x + (i - 0.5) * 0.36, z[col][items], 0.34, color=c, label=n), fmt="%.1f", fontsize=8, color=SOFT, padding=2)
    ax.set_xticks(x, [KO[i] for i in items])
    ax.set(title="12월 초 연간 예측(2022~2026): 새 구조가 낫지 않다", ylabel="평균 오차율(%)")
    ax.legend()
    save(fig, to, "07_annual")


if __name__ == "__main__":
    main()
