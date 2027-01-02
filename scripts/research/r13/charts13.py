"""13차 그림. python charts13.py --out <폴더>   숫자는 모두 결과 csv에서 읽는다."""
from __future__ import annotations

import argparse
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  (나눔고딕)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

W = Path("/home/user/w/r13")
KO = {"onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}
SIX = list(KO)
B, R, G, Y, K, L = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#b9bdc3"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8eaed", "axes.axisbelow": True, "axes.edgecolor": "#c8ccd1", "font.size": 11, "axes.unicode_minus": False, "text.color": K, "axes.labelcolor": "#555", "xtick.color": "#555", "ytick.color": "#333"})
rd = lambda n: pd.read_csv(W / f"{n}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    def save(f, n):
        f.tight_layout()
        f.savefig(out / f"{n}.png", facecolor="white", bbox_inches="tight")
        plt.close(f)

    def bars(a, names, v, lo=None, hi=None, col=None, fmt="{:+.1f}"):
        y = np.arange(len(names))[::-1]
        a.barh(y, v, color=col if col is not None else [B if x > 0 else R for x in v], height=.6)
        if lo is not None:
            a.hlines(y, lo, hi, color=K, lw=1.2)
        a.axvline(0, color="#888", lw=1)
        a.set_yticks(y, names)
        a.grid(axis="y", visible=False)
        for i, x, h in zip(y, v, hi if hi is not None else v):
            a.annotate(fmt.format(x), (max(x, h, 0), i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)

    fi = rd("final13")
    q = fi[fi.target == "NM"].set_index("item").loc[SIX]
    c = pd.read_csv(W.parent / "r12/compare12.csv")
    op = c[(c.target == "NM") & (c["view"] == "23일 9시")].set_index("item").loc[SIX, "운영 모델"]
    goal = pd.Series({"onion": 6, "clove": 1.7, "apple": 6.5, "pear": 7, "beef": 2.3, "pork": 3.5})
    f, a = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(6)[::-1]
    for v, col, m, n in ((op, L, "o", "지금 운영 모델"), (q.r12, R, "s", "12차"), (q.r13, B, "o", "13차"), (goal, K, "|", "13차 목표")):
        a.scatter(v, y, c=col, marker=m, s=170 if m == "|" else 80, label=n, zorder=3, edgecolors="white" if m != "|" else None, linewidths=1.2 if m != "|" else 2.5)
    for i, v in zip(y, q.r13):
        a.annotate(f"{v:.2f}", (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    a.set_yticks(y, [KO[i] for i in SIX])
    a.set(xlabel="평균 오차 MAPE(%), 23일 오전 9시 기준, 2022-01~2026-11 백테스트", xlim=(0, None), ylim=(-.6, 5.7))
    a.set_title("다음 달 평균 가격: 배만 크게 줄었지만 확정은 아니고, 목표에 닿은 품목은 없다", loc="left")
    a.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, -.32))
    save(f, "01_next_month")

    d = pd.read_parquet(W / "final_NM.parquet")
    d["goal"] = d.goal.astype(str)
    d = d[d.goal.between("2022-01", "2026-11")]
    f, ax = plt.subplots(3, 2, figsize=(11, 8.6))
    for i, a in zip(SIX, ax.flat):
        z = d[d["item"] == i].sort_values("goal")
        x = pd.PeriodIndex(z.goal, freq="M").to_timestamp()
        for m, col, ls, n in (("r12", R, ":", "12차"), ("r13", B, "-", "13차")):
            a.plot(x, np.expm1(z[m] - z.actual) * 100, color=col, lw=2, ls=ls, label=n)
        a.axhline(0, color="#888", lw=1)
        a.set_title(KO[i], loc="left")
        a.set_ylabel("오차(%)")
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
        a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    ax.flat[0].legend(frameon=False, ncol=2)
    save(f, "02_error_by_month")

    l = rd("learn13")
    l = l[(l.period == "B") & l.frozen.str.startswith("2017") & (l.target == "m1") & (l.model == "tree")]
    f, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    pol = ["해마다", "분기마다", "최근 3년", "최근 5년", "반감기 2년", "반감기 4년"]
    for a, g in zip(ax, ("63개 줄", "기존 6개")):
        z = l[l.group == g].set_index("policy").reindex(pol)
        bars(a, pol, z.gain_pct)
        a.set_title({"63개 줄": "63개 가격", "기존 6개": "여섯 품목"}[g], loc="left")
        a.set_xlabel("2017년 말에 배우기를 멈춘 모델보다 줄어든 오차(%)")
        a.margins(x=.15)
    f.suptitle("계속 배우면 2~3% 나아지고, 최근 자료만 배우면 나빠진다(다음 달, 트리)", x=.01, ha="left")
    save(f, "03_learning_policy")

    cu = rd("learn13_curve")
    cu = cu[(cu.target == "m1") & cu.mape.notna()]
    f, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, g in zip(ax, ("63개 줄", "기존 6개")):
        for m, col, n in (("ridge", R, "릿지"), ("tree", B, "트리")):
            z = cu[(cu.group == g) & (cu.model == m)]
            a.plot(z.experience_years, z.mape, color=col, lw=2, marker="o", ms=8, label=n)
        a.set_title({"63개 줄": "63개 가격", "기존 6개": "여섯 품목"}[g], loc="left")
        a.set(xlabel="배운 햇수(년)", ylabel="다음 달 MAPE(%)", xticks=[3, 5, 7, 9])
    ax[0].legend(frameon=False)
    save(f, "04_experience_curve")

    s = rd("failure13_share")
    s = s[(s.period == "2022~2026") & (s["item"] == "여섯 품목")]
    v = "primary_pct"
    o = s[s.target == "D30"].sort_values(v, ascending=False).cause
    f, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for a, t, n in zip(ax, ("NM", "D30"), ("다음 달(큰 오차 85건)", "30일 뒤(큰 오차 337건)")):
        bars(a, list(o), s[s.target == t].set_index("cause")[v].reindex(o), col=B, fmt="{:.0f}%")
        a.set_title(n, loc="left")
        a.margins(x=.12)
    f.suptitle("큰 오차에 함께 나타난 조건: 약 4분의 1은 표시가 없다(원인의 증명은 아님)", x=.01, ha="left")
    save(f, "05_failure_causes")

    e = rd("expert_head_NM").pivot_table(index="method", columns="item", values="mape")
    e = (e / e.loc["R12"]).mean(axis=1) * 100
    pick = {"전문가 무게 갱신 h12 e10": "전문가 무게 계속 갱신", "개발에서 정한 고정 무게": "고정 무게", "개발 최고 하나": "가장 나은 모델 하나", "과거 오차 무게 h24 p4": "과거 오차로 무게", "밴딧 h36": "밴딧(하나씩 골라 보기)", "가운데 값": "가운데 값", "상태별 무게 h24 o0.3": "시장 상태별 무게", "R12": "12차", "같은 무게": "같은 무게", "사후 최고(참고)": "답을 알고 고르기(참고)"}
    z = e.reindex(pick)
    f, a = plt.subplots(figsize=(9.5, 4.8))
    bars(a, list(pick.values()), z, col=[L if k in ("R12", "사후 최고(참고)") else B for k in pick], fmt="{:.1f}")
    a.set_xlabel("다음 달 오차, 12차 = 100 (여섯 품목 평균, 낮을수록 좋음)")
    a.set_title("상황에 맞춰 고르는 방식은 고정 무게와 차이가 없다", loc="left")
    save(f, "06_expert_selection")

    p = rd("state13_price")
    p = p[p.target == "m1"]
    f, a = plt.subplots(figsize=(9.5, 4.8))
    gs = list(dict.fromkeys(p.group))
    y = np.arange(len(gs))[::-1]
    for k, (pa, colr, n) in enumerate((("상태를 예측한 뒤 가격", B, "수급을 예측한 뒤 가격"), ("실제 상태를 안다고 침(실전 불가)", L, "실제 수급을 안다고 칠 때(실전 불가)"))):
        z = p[p.path == pa].set_index("group").gain_pct.reindex(gs)
        a.barh(y + .2 - .4 * k, z, height=.36, color=colr, label=n)
        for i, x in zip(y + .2 - .4 * k, z):
            a.annotate(f"{x:+.1f}", (max(x, 0), i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
    a.axvline(0, color="#888", lw=1)
    a.set_yticks(y, gs)
    a.grid(axis="y", visible=False)
    a.margins(x=.1)
    a.set_xlabel("직접 예측보다 줄어든 다음 달 오차(%)")
    a.set_title("수급을 먼저 예측해도 가격은 더 정확해지지 않는다", loc="left")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, -.3), ncol=2)
    save(f, "07_state_first")

    sp = rd("spike13_bench")
    sp = sp[(sp.group == "63개 줄") & (sp.aim == 50) & (sp.h == 30)]
    f, ax = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    cs = ("detect_pct", "day_precision", "first_day_precision")
    for a, c0, t, goal_ in zip(ax, cs, ("실제 사건을 미리 잡은 비율(%)", "경보가 울린 날 가운데 맞은 비율(%)", "새로 울린 첫날 가운데 맞은 비율(%)"), (80, 70, 70)):
        for k, (rule, colr) in enumerate((("13차 모델", B), ("계절 확률(같은 날수)", L), ("날마다 경보", "#8a8f98"))):
            z = sp[sp.rule == rule].set_index("event")[c0].reindex(["in_dn", "in_up"])
            q = a.bar(np.arange(2) + (k - 1) * .27, z, .25, color=colr, label=rule)
            a.bar_label(q, fmt="%.0f", fontsize=9, padding=2)
        a.axhline(goal_, color=K, lw=1, ls=":")
        a.set_xticks(range(2), ["급락", "급등"])
        a.set_title(t, loc="left", fontsize=11)
    ax[0].set_ylim(0, 112)
    ax[2].legend(frameon=False, loc="upper right")
    f.suptitle("30일 안 급변 경보(63개 가격): 계절보다 많이 잡지만, 절반은 맞지 않는다. 점선은 목표", x=.01, ha="left")
    save(f, "08_spike_alert")

    le = rd("lead13").set_index("item").loc[["clove", "beef", "pork", "onion", "apple", "pear"]]
    f, ax = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True)
    for i, a in zip(le.index, ax.flat):
        z = le.loc[i, [f"err_{h}" for h in (30, 14, 7, 3, 1)]].astype(float)
        a.plot(range(5), z, color=B, lw=2, marker="o", ms=7)
        a.axhline(5, color="#888", lw=1, ls=":")
        a.set_title(KO[i], loc="left")
        a.set_ylim(0, 11.5)
        a.set_xticks(range(5), ["30일", "14일", "7일", "3일", "1일"])
        a.annotate(f"{z.iloc[0]:.1f}", (0, z.iloc[0]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        a.annotate(f"{z.iloc[-1]:.1f}", (4, z.iloc[-1]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    for a in ax[:, 0]:
        a.set_ylabel("평균 오차(%)")
    f.suptitle("같은 날의 가격을 며칠 전에 맞힐 수 있었나(점선은 5%)", x=.01, ha="left")
    save(f, "09_when_predictable")

    pu = rd("purchase13")
    pu = pu[pu.way != "주 1회 고정"].drop_duplicates("way").sort_values("saving_pct", ascending=False)
    # ci는 원/kg 차이(음수가 절감)라 퍼센트로 바꾼다
    base = rd("purchase13").won_per_kg.iloc[0]
    f, a = plt.subplots(figsize=(9.5, 4.8))
    bars(a, list(pu.way), pu.saving_pct, col=[L if "아는" in w or "완벽" in w or "안다" in w or "안다면" in w else (B if s > 0 else R) for w, s in zip(pu.way, pu.saving_pct)], fmt="{:+.2f}%")
    a.axvline(2, color=K, lw=1, ls=":")
    a.set_xlabel("주 1회 고정 구매보다 줄어든 비용(%), 점선은 목표 2%")
    a.set_title("돼지 다섯 부위 가상 구매(냉장 2주 보관): 다음 주 값을 알아도 2%에 못 미친다", loc="left")
    save(f, "10_purchase")

    m = rd("agent13_moments")
    m = m[m.period == "head"]
    ways = ["12차 거래소(그때 맞춘 값 그대로)", "배우지 않음", "전망 규칙의 무게만 배움(12차 방식)", "태도까지 경험으로 배움(13차)"]
    f, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, i in zip(ax, ("onion", "pork")):
        bars(a, ["12차 거래소", "배우지 않음", "전망 규칙만 배움", "태도까지 배움(13차)"], m[m["item"] == i].groupby("way").distance.mean().reindex(ways), col=[L, B, B, B], fmt="{:.2f}")
        a.set_title(KO[i], loc="left")
        a.set_xlabel("실제 시장과의 거리(11개 특징 평균, 낮을수록 비슷함)")
        a.margins(x=.12)
    f.suptitle("가상 시장: 출하 행동은 실제에 가까워졌지만 양파 가격은 멀어졌고, 경험 학습 덕분은 아니다", x=.01, ha="left")
    save(f, "12_agents")

    b = rd("band13")
    piv = b.pivot(index="item", columns="target", values="cover80").reindex(SIX)[["D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6"]]
    f, a = plt.subplots(figsize=(10, 3.9))
    a.imshow(np.where((piv >= 75) & (piv <= 85), 0.0, np.where(piv < 75, 1.0, .5)), cmap=plt.matplotlib.colors.ListedColormap(["#dbe9fb", "#eceef0", "#fbd9c8"]), aspect="auto", vmin=0, vmax=1)
    for i in range(6):
        for j in range(10):
            a.text(j, i, f"{piv.iloc[i, j]:.1f}", ha="center", va="center")
    a.set_yticks(range(6), [KO[i] for i in SIX])
    a.set_xticks(range(10), ["1일", "3일", "7일", "14일", "30일", "7일 평균", "30일 평균", "다음 달", "3개월", "6개월"])
    a.grid(False)
    a.set_title("80% 범위에 실제 가격이 들어간 비율(%): 파랑은 75~85, 주황은 부족, 회색은 너무 넓음", loc="left", fontsize=11)
    save(f, "11_interval")


if __name__ == "__main__":
    main()
