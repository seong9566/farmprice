"""5차 보고서 그림. 결과 csv만 읽는다.

    python scripts/research/r5/charts5.py --out out/r5 --to docs/research/round5/charts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#ececec"
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": GRID, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 10, "figure.dpi": 160,
                         "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2})
    return plt


def save(fig, plt, to: Path, name: str, title: str, note: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, note, fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(to / name)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    args.to.mkdir(parents=True, exist_ok=True)
    plt = setup()
    day, j = pd.read_csv(args.out / "by_day.csv"), pd.read_csv(args.out / "judge.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (item, period, new, name) in zip(axes, (("pork", "~2022-07", "mtd_05", "당월 보정"), ("beef", "~2022-07", "mtd_05", "당월 보정"), ("pear", "2022~2026", "reanchor", "당월에서 다시 출발"))):
        g = day[(day["item"] == item) & (day.period == period) & (day.on != 23)]
        for c, label, color in (("oper_live" if item == "pear" else "oper", "지금 운영", GRAY), ("last", "지금 가격 그대로", ORANGE), (new, name, BLUE)):
            ax.plot(g.on, g[c], marker="o", ms=6, color=color, label=label)
            ax.annotate(f"{g[c].iloc[-1]:.1f}", (g.on.iloc[-1], g[c].iloc[-1]), xytext=(6, -3), textcoords="offset points", fontsize=9)
        ax.set_title(f"{KO[item]} ({period})")
        ax.set_xticks([8, 15, 22, 28], ["8일", "15일", "22일", "28일"])
        ax.set_ylim(0)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("다음 달 평균 오차율 (%)")
    save(fig, plt, args.to, "01_next_month_by_day.png", "이번 달에 본 가격을 넣으면 다음 달 예측이 얼마나 좋아지나", "과거로 돌려 본 결과이다. 가로축은 예측을 내는 날이다.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, item in zip(axes, ("pork", "beef")):
        g = j[(j.bundle == "DYN") & (j["item"] == item) & (j.method == "mtd_05") & (j.base == "oper")].assign(k=lambda t: t.target.str[1:].astype(int)).sort_values("k")
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.base_mape, 0.36, color=GRAY, label="지금 운영")
        ax.bar(x + 0.2, g.mape, 0.36, color=BLUE, label="당월 보정")
        for box in ax.containers:
            ax.bar_label(box, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x, ["이달 남은 날" if k == 0 else "다음 달" if k == 1 else f"{k}달 뒤" for k in g.k], fontsize=8)
        ax.set_title(KO[item])
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("오차율 (%)")
    save(fig, plt, args.to, "02_error_by_horizon.png", "당월 보정의 효과는 먼 달까지 남는다", "목표 달이 2022년 7월까지인 예측. 네 기준일(8, 15, 22, 28일)을 합쳤다.")

    p = pd.read_csv(args.out / "persistence.csv")
    p = p[(p.group == "전체") & p.k.isin([1, 2, 3, 6, 9, 12])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, items in zip(axes, (("pork", "beef"), ("onion", "apple", "pear"))):
        for item, color in zip(items, (BLUE, ORANGE, AQUA)):
            g = p[(p["item"] == item) & (p.n >= 40)]
            ax.plot(g.k, g.slope, marker="o", ms=6, color=color, label=KO[item])
        ax.axhline(0.5, color=INK, lw=1, ls=(0, (3, 3)))
        ax.set_xticks([1, 2, 3, 6, 9, 12])
        ax.set_xlabel("몇 달 뒤")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("이번 달 어긋남이 남는 비율")
    save(fig, plt, args.to, "03_persistence.png", "이번 달에 어긋난 만큼이 나중에도 남는가", "22일 기준, 모든 해. 점선은 계획에서 고정한 0.5. 0이면 되돌아가고 1이면 그대로 남는다.")

    o = pd.read_csv(args.out / "onion_2022_04.csv")
    o = o[o.known_until.str.len() == 7]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, color in (("운영", GRAY), ("지금 가격 그대로", ORANGE), ("생산량으로 계산한 값", BLUE)):
        g = o[(o.method == name)].sort_values("known_until")
        ax.plot(g.known_until, g.price, marker="o", ms=6, color=color, label=name)
    ax.axhline(710, color=INK, lw=1.2, ls=(0, (3, 3)))
    ax.annotate("실제 710원", (4, 710), xytext=(-52, 5), textcoords="offset points", fontsize=9)
    ax.set_ylim(0)
    ax.set_ylabel("원/kg")
    ax.set_xlabel("이 달 가격까지 알고 낸 예측")
    ax.legend(fontsize=9, loc="lower left")
    save(fig, plt, args.to, "04_onion_2022_04.png", "2022년 4월 양파를 언제 알 수 있었나", "가격은 12월부터 내려갔지만 운영 식은 생산이 줄었다는 계산값 쪽으로 끌어올렸다.")

    more(args, plt)


TARGET = {"onion": 7.5, "clove": 2.0, "apple": 6.5, "pear": 7.5, "beef": 3.3, "pork": 4.5}


def more(args, plt) -> None:
    """지시문 전문을 받은 뒤에 더한 그림. extra5.py가 만든 표를 읽는다."""
    read = lambda name: pd.read_csv(args.out / name)  # noqa: E731
    a, d, y, p, r, h = read("alpha_ext.csv"), read("days.csv"), read("years.csv"), read("purchase.csv"), read("ranges.csv"), read("headline.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, item in zip(axes, ("pork", "beef")):
        g = a[(a["item"] == item) & (a.k == 1) & (a.period == "~2022-07")].iloc[0]
        cols = [c for c in a.columns if c.startswith("alpha_")]
        x = [float(c[6:]) for c in cols]
        ax.plot(x, g[cols].astype(float), marker="o", ms=6, color=BLUE)
        ax.axvline(0.5, color=INK, lw=1, ls=(0, (3, 3)))
        ax.annotate("미리 정한 0.5", (0.5, float(g[cols].astype(float).max())), xytext=(5, -10), textcoords="offset points", fontsize=9)
        ax.set_title(f"{KO[item]} 다음 달 (2022년 7월까지)")
        ax.set_xlabel("이번 달에 벌어진 차이를 다음 달 예측에 옮기는 비율")
        ax.set_ylabel("오차 %")
        ax.set_ylim(0)
    save(fig, plt, args.to, "05_alpha.png", "차이를 얼마나 옮기면 좋은가", "0이면 운영 예측 그대로다. 음수는 되돌아간다고 본 경우이고 오차가 커진다. 8·15·22·28일 기준.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, item in zip(axes, ("pork", "beef")):
        g = d[(d["item"] == item) & (d.k == 1) & (d.period == "~2022-07") & (d.on >= 5)].sort_values("on")
        for c, label, color in (("oper", "지금 운영", GRAY), ("now_price", "지금 가격 그대로", ORANGE), ("mtd_05", "당월 보정", BLUE)):
            ax.plot(g.on, g[c], marker="o", ms=5, color=color, label=label)
        ax.set_title(f"{KO[item]} 다음 달")
        ax.set_xticks(g.on, [f"{v}" if v < 31 else "말일" for v in g.on])
        ax.set_xlabel("예측하는 날")
        ax.set_ylim(0)
    axes[0].set_ylabel("오차 %")
    axes[0].legend(fontsize=9)
    save(fig, plt, args.to, "06_origin_days.png", "달의 어느 날에 예측하느냐에 따른 오차", "2022년 7월까지. 월초에는 보정이 도움이 안 되고 20일 무렵부터 차이가 난다.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, item in zip(axes, ("pork", "beef")):
        g = y[(y["item"] == item) & (y.goals >= 6)]
        ax.plot(g.year, g.oper, marker="o", ms=5, color=GRAY, label="지금 운영")
        ax.plot(g.year, g.mtd_05, marker="o", ms=5, color=BLUE, label="당월 보정")
        ax.set_title(f"{KO[item]} 다음 달")
        ax.set_ylim(0)
    axes[0].set_ylabel("오차 %")
    axes[0].legend(fontsize=9)
    save(fig, plt, args.to, "07_years.png", "해마다 견준 오차", "목표 달이 여섯 달 이상 있는 해만 그렸다. 2017년 뒤로는 두 선이 가깝다.")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    g = p[p.scenario == "기준"]
    items = ["pork", "beef", "onion", "clove", "apple", "pear"]
    for i, (key, label, color) in enumerate((("E", "계절 규칙", GRAY), ("F", "지금 운영 예측", ORANGE), ("G", "새 예측", BLUE), ("Z", "답을 미리 알 때", AQUA))):
        v = [float(g[(g["item"] == it) & g.strategy.str.startswith(key)].saving_pct.iloc[0]) for it in items]
        ax.bar(np.arange(len(items)) + (i - 1.5) * 0.2, v, width=0.18, color=color, label=label)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_xticks(range(len(items)), [KO[i] for i in items])
    ax.set_ylabel("다음 달에 사는 것보다 아낀 비율 %")
    ax.set_ylim(top=5.6)
    ax.legend(fontsize=9, ncols=4, loc="upper left")
    save(fig, plt, args.to, "08_purchase.png", "22일에 미리 살지 정할 때 아낀 비율(모의)", "보관 비용을 한 달 1.5%로 가정했다. 축산의 새 예측은 당월 보정, 농산물은 4차 후보다. 경락가·도매가 기준이며 실제 매입가가 아니다.")

    fig, ax = plt.subplots(figsize=(8, 4))
    g = r[(r.k == 1) & (r.period == "2022~2026") & r.method.isin(["oper", "oper_live"])]
    items = [i for i in ["onion", "clove", "apple", "pear", "beef", "pork"] if i in set(g["item"])]
    for i, (c, label, color) in enumerate((("coverage_fixed", "고정 폭", GRAY), ("coverage_adaptive", "따라 움직이는 폭", BLUE))):
        ax.bar(np.arange(len(items)) + (i - 0.5) * 0.36, [float(g[g["item"] == it][c].iloc[0]) for it in items], width=0.34, color=color, label=label)
    ax.axhspan(75, 85, color="#e8f1fc", zorder=0)
    ax.set_xticks(range(len(items)), [KO[i] for i in items])
    ax.set_ylim(0, 100)
    ax.set_ylabel("80% 범위 안에 실제가 든 비율 %")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, plt, args.to, "09_coverage.png", "다음 달 80% 범위가 실제로 맞은 비율 (2022~2026)", "옅은 띠가 목표인 75~85%다. 한우는 어느 방식으로도 크게 모자란다.")

    fig, ax = plt.subplots(figsize=(8, 4))
    g = h[h.period == "2022~2026"].set_index(["item", "method"]).mape
    items = ["onion", "clove", "apple", "pear", "beef", "pork"]
    for i, it in enumerate(items):
        livestock = it in ("beef", "pork")
        old, new = g[(it, "oper" if livestock else "oper_live")], g[(it, "mtd_05" if livestock else "stack")]
        ax.plot([old, new], [i, i], color="#c2c2c2", lw=2, zorder=1)
        ax.scatter([old], [i], s=60, color=GRAY, zorder=2, label="지금 운영" if i == 0 else None)
        ax.scatter([new], [i], s=60, color=BLUE, zorder=2, label="가장 나은 후보(축산 5차, 농산물 4차)" if i == 0 else None)
        ax.scatter([TARGET[it]], [i], s=70, marker="|", color=INK, zorder=3, label="5차 목표" if i == 0 else None)
        ax.annotate(f"{new:.1f}", (new, i), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.set_yticks(range(len(items)), [KO[i] for i in items])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0)
    ax.set_xlabel("다음 달 오차 % (2022~2026, 8·15·22·28일 기준)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, plt, args.to, "10_targets.png", "다음 달 목표까지 남은 거리", "세로 금이 목표다. 어느 품목도 목표에 닿지 못했다. 한우·돼지는 2022년 8월 뒤 표본이 적다.")


if __name__ == "__main__":
    main()
