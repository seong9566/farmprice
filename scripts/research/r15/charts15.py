"""15차 그림. python charts15.py --out <폴더>   숫자는 모두 결과 표에서 읽는다."""
from __future__ import annotations

import argparse
from pathlib import Path

import koreanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common15 import HEAD, KO, OUT, SIX

B, R, G, K, L = "#257de0", "#f47230", "#00a07f", "#191919", "#b9bdc3"
plt.rcParams.update({"savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8eaed", "axes.axisbelow": True, "axes.edgecolor": "#c8ccd1", "font.size": 11, "axes.unicode_minus": False, "text.color": K, "axes.labelcolor": "#555", "xtick.color": "#555", "ytick.color": "#333", "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left"})
rd = lambda n: pd.read_csv(OUT / f"{n}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    def save(f, n):
        f.tight_layout()
        f.savefig(out / f"{n}.png", facecolor="white", bbox_inches="tight")
        plt.close(f)

    def groups(ax, names, series, fmt="%.1f", w=0.27):
        x, m = np.arange(len(names)), len(series)
        for j, (n, v, c) in enumerate(series):
            b = ax.bar(x + (j - (m - 1) / 2) * w, v, w - 0.02, color=c, label=n)
            ax.bar_label(b, fmt=fmt, fontsize=8.5, padding=2)
        ax.set_xticks(x, names)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.16)
        ax.legend(frameon=False, ncol=m, loc="upper right")

    fin, goals = rd("final15"), rd("goals15").set_index("항목")
    nm = fin[fin.h == 1].set_index("item").loc[list(SIX)]
    f, ax = plt.subplots(figsize=(10, 4.6))
    groups(ax, [KO[i] for i in SIX], [("12차", nm["12차"], L), ("14차", nm["14차"], R), ("15차", nm["15차"], B)], "%.2f")
    t = [goals.목표[f"{KO[i]} 다음 달"] for i in SIX]
    ax.hlines(t, np.arange(6) - 0.42, np.arange(6) + 0.42, color=K, lw=1.6, linestyles="--", label="15차 목표")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    ax.set_ylabel("평균 오차(%)")
    ax.set_title("다음 달 평균 가격 오차: 15차는 14차와 거의 같다 (2022-01~2026-11 백테스트)")
    save(f, "01_next_month_error")

    d = pd.read_parquet(OUT / "herd15_pred.parquet")
    d["item"], d["g"] = d["item"].astype(str), d.g.astype(str)
    v = d[d.g.between(*HEAD) & d.y.notna()]
    f, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, i in zip(axs, ("pork", "beef")):
        q = v[(v["item"] == i) & v.h.between(1, 12)]
        e = lambda c: ((np.exp(q[c] - q.y) - 1).abs() * 100).groupby(q.h).mean()
        for c, n, col in (("naive_ly", "작년 같은 달", L), ("naive_cal", "작년 같은 달×영업일", R), ("m", "15차", B)):
            s = e(c)
            ax.plot(s.index, s, color=col, lw=2, marker="o", ms=5, label=n)
            ax.annotate(f"{s.iloc[-1]:.1f}", (12, s.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5)
        ax.set_ylim(0)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("몇 달 앞")
        ax.set_title(f"{KO[i]} 도축 마릿수 예측 오차(%)")
    axs[0].legend(frameon=False)
    save(f, "02_slaughter_error")

    f, axs = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for ax, i in zip(axs, ("pork", "beef")):
        q = v[(v["item"] == i) & (v.h == 6)].sort_values("g")
        x = pd.PeriodIndex(q.g, freq="M").to_timestamp()
        # 협회 자료의 재배포 조건을 확인하지 못해 마릿수 대신 작년 같은 달과 견준 변화율만 그린다
        ax.axhline(0, color=L, lw=1)
        ax.plot(x, (np.exp(q.y - q.naive_ly) - 1) * 100, color=K, lw=2, label="실제")
        ax.plot(x, (np.exp(q.m - q.naive_ly) - 1) * 100, color=B, lw=2, label="여섯 달 앞 예측")
        ax.set_title(f"{KO[i]} 월 도축 마릿수, 작년 같은 달과 견준 변화(%)")
        ax.legend(frameon=False, ncol=2, loc="upper left")
    save(f, "03_slaughter_actual_vs_6m")

    q = rd("value15")
    q = q[q.h == 3]
    names = ["33개 가격", "과채류", "엽근채소", "과일", "양파", "사과", "한우", "돼지"]
    g = lambda k: [q[(q.묶음 == n) & q.물량.str.startswith(k)].gain_pct.iloc[0] for n in names]
    f, ax = plt.subplots(figsize=(11, 4.6))
    groups(ax, names, [("우리가 예측한 물량을 넣음", g("예측"), B), ("실제 물량을 미리 안다고 침(정보의 값)", g("실제"), L)], w=0.38)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("줄어든 오차(%)")
    ax.set_title("석 달 뒤 가격: 물량을 정확히 알면 도움이 되지만, 지금 예측 수준으로는 도움이 없다")
    save(f, "04_value_of_supply")

    q = rd("onionprod15").sort_values("lead", ascending=False)
    f, ax = plt.subplots(figsize=(10, 4.2))
    b = ax.bar(range(len(q)), q.전망오차, color=B, width=0.62, label="그때 월보로 셈한 생산량")
    ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
    ax.axhline(q.평년오차.iloc[0], color=R, lw=2, ls="--", label=f"평년 생산량으로 어림 {q.평년오차.iloc[0]:.1f}%")
    ax.set_xticks(range(len(q)), [f"{m}월" for m in q["기준 달"]])
    ax.set_ylabel("생산량 전망 오차(%)")
    ax.set_title("양파 생산량은 5~6월 월보부터 알 수 있다 (2011~2025년 15해)")
    ax.set_ylim(0, 19)
    ax.legend(frameon=False, loc="upper right")
    save(f, "05_onion_production_lead")

    q = pd.read_csv(OUT / "season15_rows.csv")
    q = q[(q["item"] == "onion") & (q.연산 >= 2016)]
    f, ax = plt.subplots(figsize=(10, 4.4))
    for c, n, col in (("actual", "실제", K), ("관측 월보 전망", "6월 생산량 전망으로 셈", B), ("14차 장기 모델", "14차 장기 모델", R)):
        ax.plot(q.연산, np.exp(q[c]), color=col, lw=2, marker="o", ms=6, label=n)
    ax.set_ylim(0)
    ax.set_xticks(q.연산)
    ax.set_ylabel("7월~이듬해 3월 평균(원/kg)")
    ax.set_title("양파 한 해 평균 도매가: 평균 오차 9.0% 대 19.5% (열 해, 사전 등록 아님)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.margins(y=0.2)
    save(f, "06_onion_season_average")

    q = rd("twin15_shock")
    f, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(q))[::-1]
    ax.barh(y + 0.2, q["실제 가격 변화(%)"], 0.36, color=K, label="실제")
    ax.barh(y - 0.2, q["트윈 가격 변화(%)"], 0.36, color=B, label="디지털 트윈")
    ax.set_yticks(y, [f"{a.split('(')[0].strip()} · {p}" for a, p in zip(q.사건, q.판정)])
    for a, s, t in zip(y, q["실제 가격 변화(%)"], q["트윈 가격 변화(%)"]):
        for o, z in ((0.2, s), (-0.2, t)):
            ax.text(z + (2 if z >= 0 else -2), a + o, f"{z:.0f}", va="center", ha="left" if z >= 0 else "right", fontsize=9)
    ax.axvline(0, color="#999", lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    ax.set_title("지난 충격 열 번의 가격 변화(%): 큰 흉작의 폭은 못 따라간다")
    ax.legend(frameon=False, loc="lower right")
    save(f, "07_twin_replay")

    if (OUT / "transfer15_year.csv").exists():
        q = rd("transfer15_year")
        q = q[(q.품목 == "돼지") & (q["몇 달 뒤"] == 6)]
        f, ax = plt.subplots(figsize=(12, 4.6))
        groups(ax, q.해.astype(str), [("국내 자료만", q["국내만(%)"], L), ("12차", q.iloc[:, -1], R), ("해외 전이", q["해외 전이(%)"], B)])
        ax.set_ylabel("평균 오차(%)")
        ax.set_title("돼지 여섯 달 뒤 가격 오차, 해마다")
        save(f, "08_pork_transfer_by_year")

    q = rd("alarmcheck15")
    q = q[(q.정밀도 >= 80) & (q.재현율 >= 80)]
    f, ax = plt.subplots(figsize=(12, 4.8))
    groups(ax, [f"{a}일 {t}%\n{d}\n{'하루' if g == '하루' else '7일 평균'}" for a, t, d, g in zip(q["며칠 안"], q["문턱(%)"], q.방향, q.가격)], [("아무 때나 울림", q["늘 울리면"], L), ("15차 경보", q.정밀도, B), ("15차 경보, 오늘 값 기준", q["오늘 값 기준 정밀도"], R)], "%.0f")
    ax.axhline(80, color=K, lw=1.2, ls="--")
    ax.set_ylim(0, 105)
    ax.set_ylabel("맞은 경보(%)")
    ax.set_title("80/80을 넘은 11칸도 오늘 값 기준으로 세면 모두 80% 아래다")
    save(f, "09_alarm_check")

    q = rd("purchase15")
    names = ["양파", "깐마늘", "사과", "배", "한우", "돼지", "돼지 삼겹살", "돼지 목심", "돼지 앞다리"]
    g = lambda k: [q[(q.품목 == n) & q.방법.str.startswith(k)]["절감(%)"].iloc[0] for n in names]
    f, ax = plt.subplots(figsize=(12, 4.8))
    groups(ax, names, [("15차 예측대로", g("15차"), B), ("평년 계절대로", g("평년"), R), ("앞날을 다 알 때", g("앞날"), L)])
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("달마다 사기보다 준 비용(%)")
    ax.set_title("미리 사 두기 가상 계산: 돼지는 계절 규칙만으로 충분하다 (비용은 가정)")
    save(f, "10_purchase")

    q = rd("fx15")
    f, ax = plt.subplots(figsize=(10, 4.4))
    for (i, c, k), col in zip((("돼지고기", "전체", "환율 → 수입 단가(원)"), ("소고기", "전체", "환율 → 수입 단가(원)"), ("돼지고기", "전체", "수입 단가(원) → 국내 도매가")), (B, G, R)):
        z = q[(q.품목 == i) & (q.구분 == c) & (q.고리 == k)].sort_values("달 뒤")
        ax.plot(z["달 뒤"], z["누적 전가율"], color=col, lw=2, marker="o", ms=5, label=f"{i} {k}")
        ax.fill_between(z["달 뒤"], z.아래95, z.위95, color=col, alpha=0.1, lw=0)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("몇 달 뒤")
    ax.set_ylabel("1 오를 때 따라 오르는 몫")
    ax.set_title("환율은 수입 단가에 바로 옮겨 가지만 국내 도매가까지는 확인되지 않는다")
    ax.legend(frameon=False)
    save(f, "11_fx_passthrough")

    d = pd.read_parquet(OUT / "final15_pred.parquet")
    f, axs = plt.subplots(3, 2, figsize=(13, 9))
    for ax, i in zip(axs.ravel(), SIX):
        q = d[(d["item"] == i) & (d.h == 1) & d.goal.between(*HEAD)].sort_values("goal")
        x = pd.PeriodIndex(q.goal, freq="M").to_timestamp()
        ax.fill_between(x, np.exp(q.lo80), np.exp(q.hi80), color=B, alpha=0.13, lw=0, label="80% 범위")
        ax.plot(x, np.exp(q.y), color=K, lw=2, label="실제")
        ax.plot(x, np.exp(q.R15), color=B, lw=1.8, label="한 달 앞 예측")
        ax.set_title(f"{KO[i]} (원/kg)")
    axs[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    save(f, "12_actual_vs_forecast")


if __name__ == "__main__":
    main()
