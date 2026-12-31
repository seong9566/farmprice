"""14차 그림. python charts14.py --out <폴더>   숫자는 모두 결과 csv에서 읽는다."""
from __future__ import annotations

import argparse
from pathlib import Path

import koreanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common14 import C, KO, OUT, SIX

B, R, G, K, L = "#257de0", "#f47230", "#00b894", "#191919", "#b9bdc3"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8eaed", "axes.axisbelow": True, "axes.edgecolor": "#c8ccd1", "font.size": 11, "axes.unicode_minus": False, "text.color": K, "axes.labelcolor": "#555", "xtick.color": "#555", "ytick.color": "#333", "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left"})
SIX = list(SIX)
from atlas14 import ISO  # noqa: E402

NAT = {**{k: v[2] for k, v in ISO.items()}, "모두": "모두"}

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

    def hbar(ax, names, v, d=1, unit="%", color=None):
        y = np.arange(len(v))[::-1]
        ax.barh(y, v, height=0.62, color=color or [B if x >= 0 else R for x in v])
        ax.set_yticks(y, names)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color="#999", lw=0.8)
        pad = (max(max(v), 0) - min(min(v), 0)) * 0.015
        for a, b in zip(y, v):
            ax.text(b + (pad if b >= 0 else -pad), a, f"{b:.{d}f}{unit}", va="center", ha="left" if b >= 0 else "right", fontsize=9.5)
        ax.margins(x=0.24)

    f14, goals = rd("final14"), rd("goals14")
    # 1 다음 달 오차: 12·13·14차와 목표
    nm = f14[f14.target == "NM"].set_index("item").loc[SIX]
    f, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(6)
    for j, (c, n, col) in enumerate((("r12", "12차", L), ("r13", "13차", R), ("r14", "14차", B))):
        b = ax.bar(x + (j - 1) * 0.27, nm[c], 0.25, color=col, label=n)
        ax.bar_label(b, fmt="%.2f", fontsize=8.5, padding=2)
    g = goals[goals["항목"].str.endswith("다음 달")].set_index("항목")
    ax.hlines([g["목표"][f"{KO[i]} 다음 달"] for i in SIX], x - 0.42, x + 0.42, color=K, lw=1.6, linestyles="--", label="14차 목표")
    ax.set_xticks(x, [KO[i] for i in SIX])
    ax.set_ylabel("평균 오차(%)")
    ax.set_title("다음 달 평균 가격 오차, 2022-01~2026-11 백테스트")
    ax.set_ylim(0, 10)
    ax.legend(frameon=False, ncol=4, loc="upper right")
    save(f, "01_next_month_error")
    # 2 해외 자료 효과
    h = rd("h1_14")
    h = h[h["모델"].str.startswith("tree") & (h["견줌"] == "tree|한국만")]
    f, axs = plt.subplots(1, 4, figsize=(15, 4), sharey=False)
    for ax, (hh, z) in zip(axs, h.groupby("h")):
        hbar(ax, z["모델"].str.replace("tree|", "").tolist(), z.gain_pct.tolist(), 1)
        ax.axvline(5, color=K, ls="--", lw=1.2)
        ax.set_title(f"{hh}달 뒤")
    f.suptitle("해외 자료를 더했을 때 오차가 준 몫 (63개 가격, 점선은 목표 5%)", x=0.01, ha="left", fontweight="bold")
    save(f, "02_transfer_gain")
    # 3 나라별 기여
    c = rd("country14")
    pv = c.pivot(index="나라", columns="기간", values="준 몫(%)")
    pv = pv.sort_values(pv.columns[1])
    f, ax = plt.subplots(figsize=(9, 6.2))
    y = np.arange(len(pv))
    ax.hlines(y, pv.iloc[:, 0], pv.iloc[:, 1], color=L, lw=2)
    ax.scatter(pv.iloc[:, 0], y, s=55, color=R, label=pv.columns[0], zorder=3)
    ax.scatter(pv.iloc[:, 1], y, s=55, color=B, label=pv.columns[1], zorder=3)
    ax.set_yticks(y, [NAT.get(i, i) for i in pv.index])
    ax.axvline(0, color="#777", lw=1)
    ax.set_xlabel("한 나라만 더했을 때 다음 달 오차가 준 몫(%)")
    ax.set_title("나라별 기여: 두 기간의 순서가 다르다")
    ax.legend(frameon=False)
    save(f, "03_country_contribution")
    # 4 처음 보는 나라
    u = rd("unseen14_1")
    f, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(u))
    for j, (cc, col) in enumerate((("그대로", L), ("자기 나라만", R), ("다른 나라만", B))):
        ax.bar(x + (j - 1) * 0.27, u[cc], 0.25, color=col, label=cc)
    ax.set_xticks(x, [NAT.get(i, i) for i in u.country])
    ax.set_ylabel("다음 달 오차(%)")
    ax.set_title("한 번도 배우지 않은 나라의 다음 달 예측")
    ax.legend(frameon=False)
    save(f, "04_unseen_country")
    # 5 실패 모델 제외
    h = rd("h2_14")
    h = h[h["목표"] == "NM"].drop_duplicates("모델").head(26).sort_values("gain_pct", ascending=False)
    f, ax = plt.subplots(figsize=(9, 8))
    hbar(ax, h["모델"].replace({"r13": "13차 최종", "S": "13차 계속 배우는 결합"}).tolist(), h.gain_pct.tolist(), 1)
    ax.axvline(5, color=K, ls="--", lw=1.2)
    ax.set_title("전문가 고르기와 제외: 12차보다 오차가 준 몫\n(여섯 품목 다음 달, 점선은 목표 5%, 보정 뒤 유의한 것 없음)")
    save(f, "05_model_failure")
    # 6 사후 최적과 우연
    k = rd("luck_NM")
    f, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(k))
    for j, (cc, col) in enumerate((("13차", L), ("가짜 전문가로 고른 최고", R), ("달마다 최고(정답 보고)", B))):
        b = ax.bar(x + (j - 1) * 0.27, k[cc], 0.25, color=col, label=cc)
        ax.bar_label(b, fmt="%.1f", fontsize=8.5, padding=2)
    ax.set_xticks(x, [KO[i] for i in k["item"]])
    ax.set_ylabel("오차(%)")
    ax.set_title("정답을 보고 고른 최고는 대부분 우연으로도 나온다")
    ax.legend(frameon=False)
    save(f, "06_luck")
    # 7 배
    m = rd("pear14_month")
    f, ax = plt.subplots(figsize=(11, 4))
    d = m.e12 - m.e13
    ax.bar(np.arange(len(m)), d, color=[B if v >= 0 else R for v in d], width=0.8)
    ax.set_xticks(np.arange(0, len(m), 6), m.goal[::6])
    ax.set_ylabel("오차가 준 폭(%p)")
    ax.set_title("배: 13차가 12차보다 줄인 오차, 달마다 (두 달에 몰려 있다)")
    save(f, "07_pear_months")
    # 8 경보
    e = rd("risk14_event")
    e = e[(e.h == 30) & (e["목표 정밀도"] == 0.7) & (e["문턱"] == "품목별")]
    f, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, cc, t in ((axs[0], "정밀도", "울렸을 때 맞은 몫"), (axs[1], "탐지율", "사건을 미리 잡은 몫")):
        q = e.pivot(index="규칙", columns="방향", values=cc).loc[["14차", "남은 폭", "계절", "변동성", "무작위"]]
        x = np.arange(5)
        for j, (dd, col) in enumerate((("오름", B), ("내림", R))):
            b = ax.bar(x + (j - 0.5) * 0.36, q[dd], 0.34, color=col, label=dd)
            ax.bar_label(b, fmt="%.0f", fontsize=9, padding=2)
        ax.set_xticks(x, q.index)
        ax.set_ylim(0, 100)
        ax.set_title(t)
    axs[0].legend(frameon=False)
    f.suptitle("30일 안 급등락 경보, 63개 가격, 같은 횟수로 맞춘 비교(%)", x=0.01, ha="left", fontweight="bold")
    save(f, "08_alarm")
    # 9 잡음
    n = rd("risk14_noise")
    n = n[n.h == 7].assign(차이=lambda z: z["맞은 몫(%)"] - z["아무 날이나 울렸을 때(%)"])
    f, ax = plt.subplots(figsize=(9.5, 4.2))
    q = n.groupby(["item", "가격"])["차이"].mean().unstack().loc[SIX]
    x = np.arange(6)
    for j, (cc, col) in enumerate((("그날 값", L), ("7일 평균", B))):
        b = ax.bar(x + (j - 0.5) * 0.36, q[cc], 0.34, color=col, label=f"{cc}으로 센 사건")
        ax.bar_label(b, fmt="%.0f", fontsize=9, padding=2)
    ax.axhline(0, color="#777", lw=1)
    ax.set_xticks(x, [KO[i] for i in SIX])
    ax.set_ylabel("아무 날이나 울린 것보다 더 맞은 폭(%p)")
    ax.set_title("7일 경보: 잡음을 걷어 내면 한우·돼지의 실력은 거의 없다")
    ax.legend(frameon=False)
    save(f, "09_alarm_noise")
    # 10 포함률
    p = rd("prob14")
    q = p.pivot(index="item", columns="target", values="포함 80%").loc[SIX, ["D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6"]]
    f, ax = plt.subplots(figsize=(10, 4))
    v = q.to_numpy()
    im = ax.imshow(np.abs(v - 80), cmap="Blues", vmin=0, vmax=30, aspect="auto")
    for i in range(6):
        for j in range(10):
            ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", color="white" if abs(v[i, j] - 80) > 18 else K, fontweight="bold" if not 75 <= v[i, j] <= 85 else "normal")
    ax.set_xticks(range(10), ["1일", "3일", "7일", "14일", "30일", "7일평균", "30일평균", "다음달", "3개월", "6개월"])
    ax.set_yticks(range(6), [KO[i] for i in SIX])
    ax.grid(visible=False)
    ax.set_title("80% 범위가 실제를 담은 몫(%), 굵은 글씨는 목표 75~85% 밖")
    save(f, "10_coverage")
    # 11 장기
    h = rd("long14_h")
    h = h[h["대상"] == "63개 가격"]
    f, ax = plt.subplots(figsize=(10, 4.6))
    for cc, col, ls in (("지금 가격", L, "-"), ("평년 계절", "#8a9099", "--"), ("한국만", R, "-"), ("함께", B, "-")):
        ax.plot(h["달 뒤"], h[cc], color=col, ls=ls, lw=2, marker="o", ms=5)
        ax.text(13.15, h[cc].iloc[-1] + (0.7 if cc == "한국만" else -0.7 if cc == "함께" else 0), cc, va="center", fontsize=10)
    ax.set_xlim(0.7, 14.6)
    ax.set_ylim(0)
    ax.set_xticks(range(1, 14))
    ax.set_xlabel("몇 달 뒤")
    ax.set_ylabel("오차(%)")
    ax.set_title("장기 예측 오차, 63개 가격")
    save(f, "11_long_term")
    # 12 갱신
    z = rd("long14_update").set_index("품목")
    f, ax = plt.subplots(figsize=(10, 4.6))
    for i, (n_, r) in enumerate(z.iterrows()):
        ax.plot(-r.index.astype(int), r.values, lw=2, marker="o", ms=4, color=[B, R, G, "#7a5cd6", "#f2a600", "#191919"][i], label=n_)
    ax.set_xticks(range(-13, 0), [f"{k}달 전" for k in range(13, 0, -1)], fontsize=9)
    ax.set_ylabel("오차(%)")
    ax.set_title("같은 달을 달마다 다시 예측하면 언제 정확해지나")
    ax.legend(frameon=False, ncol=3)
    save(f, "12_update")
    # 13 회복
    r = rd("recover14")
    r = r[r["구간"] == "모두"]
    f, ax = plt.subplots(figsize=(8, 3))
    hbar(ax, r["방법"].tolist(), r["평균 어긋남(달)"].tolist(), 2, "달", color=B)
    ax.set_title("크게 움직인 뒤 절반 되돌아오는 때를 맞힌 정확도(어긋난 달 수)")
    save(f, "13_recovery")
    # 14 경제성
    b = rd("biz14")
    b = b[(b["누가"] == "농가") & b["품목"].isin(["양파", "사과", "배"])]
    q = b.pivot(index="품목", columns="규칙", values="평균 이득(%)")[["AI(해외 함께)", "평년 계절", "늘 석 달 뒤", "앞날을 안다면"]]
    f, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(3)
    for j, (cc, col) in enumerate(zip(q, (B, R, G, L))):
        t = ax.bar(x + (j - 1.5) * 0.2, q[cc], 0.19, color=col, label=cc)
        ax.bar_label(t, fmt="%.0f", fontsize=9, padding=2)
    ax.set_xticks(x, q.index)
    ax.set_ylabel("바로 팔기보다 는 이득(%)")
    ax.set_title("농가가 저장했다 팔 때(가상, 9번의 해): 단순 규칙을 확실히 이기지 못한다")
    ax.legend(frameon=False)
    save(f, "14_business")
    print(len(list(out.glob("*.png"))), "장", C)


if __name__ == "__main__":
    main()
