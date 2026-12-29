"""7차 보고서 그림. 결과 파일만 읽는다.

    python scripts/research/r7/charts7.py --out out/r7 --to docs/research/round7/charts     # koreanize-matplotlib(나눔고딕) 필요
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00a884", "#9c9c9c", "#191919", "#666666", "#ececec"
KO = {"onion": "양파", "bulb": "통마늘", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
NAME = {"D7": "7일", "D30": "30일", "NM": "다음 달", "M3": "3개월", "M6": "6개월", "ANN": "연간"}
for font in (Path(importlib.util.find_spec("koreanize_matplotlib").origin).parent / "fonts").glob("NanumGothic*.ttf"):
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

    t = pd.read_csv(o / "targets.csv")
    t = t[((t.target == "NM") & (t["view"].isin(["d23", "all"]) & ((t["view"] == "d23") | (t["item"] == "bulb")))) | ((t.target != "NM") & t["view"].isin(["all", "12월 초"]))]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, item in zip(axes.flat, KO, strict=False):
        g = t[t["item"] == item].set_index("target").reindex([n for n in NAME if n in set(t[t["item"] == item].target)])
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.oper, 0.38, color=GRAY, label="운영(7·30일은 현재 가격 그대로)")
        b = ax.bar(x + 0.2, g.r7, 0.38, color=BLUE, label="7차")
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=SOFT, padding=2)
        ax.hlines(g.goal, x - 0.42, x + 0.42, color=INK, lw=2, label="목표")
        ax.set_xticks(x, [NAME[n] for n in g.index])
        ax.set_title(KO[item])
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center")
    fig.suptitle("목표와 실제 오차(MAPE %, 2022-01~2026-11 백테스트. 다음 달은 23일 기준)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "01_targets")

    d = pd.read_csv(o / "by_day.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, item in zip(axes.flat, ("pork", "beef", "onion", "clove", "apple", "pear"), strict=True):
        g = d[d["item"] == item].sort_values("on")
        for c, k, n in ((GRAY, "base", "운영"), (ORANGE, "S_last", "마지막 가격 절반 보정"), (BLUE, "r7_served", "7차")):
            ax.plot(g.on, g[k], color=c, lw=2, label=n)
        ax.axvline(23, color=SOFT, lw=1, ls=":")
        ax.set(title=KO[item], xlabel="예측한 날(일)", ylim=(0, None))
    axes[0, 0].set_ylabel("다음 달 평균 오차율(%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("다음 달 예측은 달이 찰수록 정확해진다(점선은 23일)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "02_next_month_by_day")

    c = pd.read_csv(o / "coverage.csv").query("period == 'head' and view == 'all'")
    c = c[c.target.isin(NAME)]
    c["label"] = c["item"].map(KO) + " " + c.target.map(NAME)
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    y = np.arange(len(c))
    ax.axvspan(75, 85, color=AQUA, alpha=0.15, lw=0)
    ax.hlines(y, c.cover80_low, c.cover80_high, color=BLUE, lw=2)
    ax.plot(c.cover80, y, "o", color=BLUE)
    ax.set_yticks(y, c.label, fontsize=8)
    ax.set(title="80% 범위의 실제 포함률(초록 띠가 통과 기준 75~85%)", xlabel="포함률(%), 가로선은 90% 구간", xlim=(40, 100))
    ax.grid(axis="x", color=GRID)
    save(fig, to, "03_coverage")

    s = pd.read_csv(o / "spikes.csv")
    s = s[s.target.isin(["D30", "NM"]) & s.kind.isin(["급등", "급락", "평소"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, target in zip(axes, ("D30", "NM"), strict=True):
        g = s[s.target == target]
        labels = [f"{KO[i]}\n{k}" for i, k in zip(g["item"], g.kind, strict=True)]
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.base, 0.38, color=GRAY, label="운영(30일은 현재 가격)")
        ax.bar(x + 0.2, g.r7, 0.38, color=BLUE, label="7차")
        ax.set_xticks(x, labels, fontsize=7)
        ax.set(title=f"{NAME[target]}{' 뒤' if target == 'D30' else ''}: 크게 움직인 때와 평소의 오차", ylabel="평균 오차율(%)")
    axes[0].legend(fontsize=8)
    save(fig, to, "04_spikes")

    lim = pd.read_csv(o / "limits.csv").dropna(subset=["need_r2_pct"])
    lim["label"] = lim["item"].map(KO) + " " + lim.target.map(NAME)
    lim = lim.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 8.5))
    y = np.arange(len(lim))
    ax.hlines(y, lim.got_r2_pct.clip(lower=-30), lim.need_r2_pct.clip(lower=-30), color="#c2c2c2", lw=2)
    ax.plot(lim.got_r2_pct.clip(lower=-30), y, "o", color=BLUE, label="7차가 미리 안 몫")
    ax.plot(lim.need_r2_pct.clip(lower=-30), y, "D", color=INK, ms=5, label="목표에 닿는 데 필요한 몫")
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(y, lim.label, fontsize=8)
    ax.set(title="가격 변화 가운데 미리 알아야 하는 몫과 실제로 안 몫", xlabel="가격 변화의 분산 가운데 미리 아는 몫(%). 0은 '지금 가격 그대로'와 같음")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", color=GRID)
    save(fig, to, "05_need_vs_got")

    cards = json.loads((o / "service7.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, (item, card) in zip(axes.flat, cards.items(), strict=False):
        rows = [(k.replace(" 월평균", "").replace("개월 뒤", "개월"), v) for k, v in {**card.get("2~9 단기 예측", {}), **card["2~9 월 예측"]}.items() if "평균" not in k or "월평균" in k]
        x = np.arange(len(rows) + 1)
        now = card["1 현재 가격"]
        ax.plot(0, now, "o", color=INK)
        mid = np.array([v["예상 가격"] for _, v in rows], float)
        lo = np.array([v["80% 범위"][0] or np.nan for _, v in rows], float)
        hi = np.array([v["80% 범위"][1] or np.nan for _, v in rows], float)
        ax.vlines(x[1:], lo, hi, color=BLUE, lw=3, alpha=0.35)
        ax.plot(x[1:], mid, "o", color=BLUE)
        ax.axhline(now, color=SOFT, lw=1, ls=":")
        ax.set_xticks(x, ["현재", *(k for k, _ in rows)], fontsize=7, rotation=30)
        ax.set_title(f"{card['품목']} ({card['기준일']})")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "검은 점: 현재 가격(원/kg)\n파란 점: 예상 가격\n파란 띠: 80% 범위\n\n도매가·경락가 기준이며\n소매가·실제 매입가가 아님.\n실전 채점 전의 예측", fontsize=10, color=SOFT, va="center")
    fig.suptitle("가장 최근 기준일의 예측", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "06_latest")

    p = pd.read_csv(o / "purchase7.csv").query("period == '2022~' and strategy == '5 7차 단기 예측 기반'")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lab = []
    for y, r in enumerate(p.itertuples()):
        for col, dy, mid, lo, hi, name in ((BLUE, 0.13, r.saving_vs_weekly_pct, r.vs_weekly_low, r.vs_weekly_high, "주 1회 구매 대비"), (ORANGE, -0.13, r.saving_vs_oper_pct, r.vs_oper_low, r.vs_oper_high, "운영 예측 기반 구매 대비")):
            ax.hlines(y + dy, lo, hi, color=col, lw=2)
            ax.plot(mid, y + dy, "o", color=col, label=name if y == 0 else None)
        lab.append(f"{KO[r.item]} {r.scenario}")
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(range(len(lab)), lab, fontsize=8)
    ax.set(title="7차 단기 예측으로 산 가상 가게의 절감률(2022년 이후)", xlabel="절감률(%), 가로선은 90% 구간. 0보다 오른쪽이면 더 쌈")
    ax.legend(fontsize=8)
    ax.grid(axis="x", color=GRID)
    save(fig, to, "07_purchase")


if __name__ == "__main__":
    main()
