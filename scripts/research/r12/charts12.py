"""12차 그림. python scripts/research/r12/charts12.py --out <폴더>"""
from __future__ import annotations

import argparse
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  (나눔고딕)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common12 import KO, OUT, SIX

B, R, G, Y, K, L = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#b9bdc3"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8eaed", "axes.axisbelow": True, "axes.edgecolor": "#c8ccd1", "font.size": 11, "axes.unicode_minus": False, "text.color": K, "axes.labelcolor": "#555", "xtick.color": "#555", "ytick.color": "#333"})


def save(f, out, n):
    f.tight_layout()
    f.savefig(out / f"{n}.png", facecolor="white", bbox_inches="tight")
    plt.close(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(OUT / "goals12.csv")
    c = pd.read_csv(OUT / "compare12.csv")
    q = g[g.target == "NM"].set_index("item").loc[list(SIX)]
    e = c[(c.target == "NM") & (c["view"] == "23일 9시")].set_index("item").loc[list(SIX)]
    f, a = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(6)[::-1]
    for v, col, m, n in ((e["운영 모델"], L, "o", "지금 운영 모델"), (q.A, R, "s", "10·11차 최종"), (q.r12, B, "o", "12차 최종"), (q.goal, K, "|", "목표")):
        a.scatter(v, y, c=col, marker=m, s=170 if m == "|" else 80, label=n, zorder=3, edgecolors="white" if m != "|" else None, linewidths=1.2 if m != "|" else 2.5)
    for i, v in zip(y, q.r12):
        a.annotate(f"{v:.2f}", (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    a.set_yticks(y, [KO[i] for i in SIX]); a.set_xlabel("평균 오차 MAPE(%), 23일 오전 9시 기준, 2022-01~2026-11"); a.set_xlim(0); a.set_ylim(-.6, 5.7)
    a.set_title("다음 달 평균 가격 오차: 목표에 닿은 품목은 없다", loc="left"); a.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, -.32)); save(f, out, "01_next_month")

    d = pd.read_parquet(OUT / "main12_final.parquet")
    from score12 import views
    v = views(d[d.period == "head"])["23일 9시"]
    f, ax = plt.subplots(3, 2, figsize=(11, 8.6))
    for i, a in zip(SIX, ax.flat):
        z = v[(v["item"] == i) & (v.name == "NM")].sort_values("goal")
        x = pd.PeriodIndex(z.goal, freq="M").to_timestamp()
        if i == "pork":
            a.plot(x, np.expm1(z.r12 - z.actual) * 100, color=B, lw=2); a.axhline(0, color="#888", lw=1); a.set_ylabel("오차(%)"); a.set_title("돼지(예측 오차만 표시)", loc="left")
        else:
            a.plot(x, np.exp(z.actual), color=K, lw=2, label="실제"); a.plot(x, np.exp(z.r12), color=B, lw=2, ls="--", label="12차 예측"); a.set_title(KO[i], loc="left"); a.set_ylabel("원/kg")
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator()); a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    ax.flat[0].legend(frameon=False); save(f, out, "02_actual_vs_forecast")

    b = pd.read_csv(OUT / "behav12.csv")
    b = b[(b.period == "head") & ((b.key == "전체") | b.actor.str.contains("월 도축|수입업체|재고|소비"))]
    n = [f"{r.actor} {'다음 달' if r.h == 1 else f'{r.h}일'}" for r in b.itertuples()]
    f, a = plt.subplots(figsize=(9.5, 5.6)); y = np.arange(len(b))[::-1]
    a.hlines(y, b.vs_simple_low, b.vs_simple_high, color=L, lw=3); a.scatter(b.vs_simple_pct, y, c=[B if x > 0 else R for x in b.vs_simple_low], s=70, zorder=3)
    a.axvline(0, color="#888", lw=1); a.axvline(15, color=K, lw=1, ls=":"); a.text(15.4, len(b) - .6, "목표 15%", fontsize=9)
    a.set_yticks(y, n); a.set_xlabel("가장 나은 단순 기준보다 줄어든 오차(%), 막대는 90% 구간. 파랑은 0보다 확실히 큼"); a.set_title("행동 예측: 목표를 넘은 묶음은 7일 경매 출하뿐", loc="left"); save(f, out, "03_behavior")

    r = pd.read_csv(OUT / "risk12.csv"); r = r[r.group == "63개 줄"]
    f, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for a, s, t in zip(ax, ("up", "dn"), ("급등", "폭락")):
        z = r[r.side == s].sort_values("h"); x = np.arange(3); w = .26
        for k, (m, col, nm) in enumerate((("season_auc", L, "제철 확률"), ("p10_auc", R, "10차"), ("p12_auc", B, "12차"))):
            p = a.bar(x + (k - 1) * w, z[m], w - .03, color=col, label=nm)
            a.bar_label(p, fmt=lambda q: "" if q != q or q == 0 else f"{q:.2f}", fontsize=8.5)
        a.set_xticks(x, [f"{h}일" for h in z.h]); a.set_ylim(.5, 1); a.axhline(.75, color=K, ls=":", lw=1); a.set_title(t, loc="left"); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("AUC (0.5 = 찍기, 점선 = 목표 0.75)"); ax[1].legend(frameon=False, ncol=3, loc="upper right", fontsize=9); save(f, out, "04_risk_auc")

    s = pd.read_csv(OUT / "scenario12.csv")
    f, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a, i in zip(ax, ("양파", "돼지")):
        z = s[s["item"] == i]; y = np.arange(len(z))[::-1]
        a.hlines(y, z.low, z.high, color=L, lw=4); a.scatter(z.peak_change_pct, y, color=B, s=55, zorder=3, label="가상 거래소(가운데 값, 막대는 80%)"); a.scatter(z.past_elastic_pct, y, color=R, marker="D", s=45, zorder=3, label="과거 탄력성으로 옮긴 값")
        a.axvline(0, color="#888", lw=1); a.set_yticks(y, z.scenario, fontsize=9); a.set_title(i, loc="left"); a.set_xlabel("충격이 없을 때와의 가장 큰 가격 차이(%)")
    f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04)); save(f, out, "05_scenarios")

    p = pd.read_csv(OUT / "purchase12.csv"); p = p.sort_values("saving_pct")
    f, a = plt.subplots(figsize=(9.5, 7)); y = np.arange(len(p))
    a.hlines(y, p.saving_low, p.saving_high, color=L, lw=3); a.scatter(p.saving_pct, y, c=[B if t else "#888" for t in p.proven], s=60, zorder=3); a.axvline(0, color="#888", lw=1)
    a.set_yticks(y, p.buyer + " " + p["item"]); a.set_xlabel("예측을 쓴 구매의 비용 절감(%). 파랑은 보정 뒤에도 남은 것. 도매가격 가상 계산"); a.set_title("구매 모의: 확인된 절감은 돼지 0.5~0.6%뿐", loc="left"); save(f, out, "06_purchase")

    m = pd.read_csv(OUT / "market12_ablate.csv")
    f, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, (i, z) in zip(ax, m.groupby("item", sort=False)):
        z = z.set_index("off"); k = ["vol1", "vol4", "vol13", "ac1", "ac4", "skew4"]; x = np.arange(6)
        a.bar(x - .2, z.loc["전체", k], .37, color=B, label="가상 거래소"); a.bar(x + .2, z.loc[[t for t in z.index if t.startswith("실제")][0], k], .37, color=R, label="실제 2013~2021"); a.set_xticks(x, ["주 변동", "4주 변동", "13주 변동", "자기상관 1주", "자기상관 4주", "4주 비대칭"], fontsize=8.5); a.set_title(i, loc="left"); a.axhline(0, color="#888", lw=1); a.grid(axis="x", visible=False)
    ax[0].legend(frameon=False); save(f, out, "07_market_fit")

    if (OUT / "bench12.csv").exists():
        z = pd.read_csv(OUT / "bench12.csv").sort_values("auc_half"); y = np.arange(len(z))
        llm = z.model.str.contains("qwen|gemma|exaone")
        f, a = plt.subplots(figsize=(9.5, 6)); a.barh(y, z.auc_half - .5, left=.5, color=[R if t else B for t in llm], height=.68)
        for i, t in zip(y, z.auc_half):
            a.text(max(t, .5) + .005, i, f"{t:.2f}", va="center", fontsize=9)
        a.set_yticks(y, z.model); a.axvline(.5, color="#888", lw=1); a.set_xlabel("질문 종류별 AUC의 평균(모두 답한 질문 88~89개). 0.5 = 찍기. 주황은 언어 모델, 파랑은 규칙·머신러닝"); a.set_title("행동 질문에 답한 AI 비교", loc="left"); save(f, out, "08_ai_benchmark")

    x = pd.read_csv(OUT / "expand12_score.csv"); x = x[x.kind != "전체"]
    f, ax = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for a, (t, nm) in zip(ax, (("d7", "7일 뒤"), ("d30", "30일 뒤"), ("m1", "다음 달 평균"))):
        z = x[x.target == t].reset_index(drop=True); y = np.arange(len(z))[::-1]
        a.scatter(z[["now", "season"]].min(axis=1), y, color=L, s=70, label="가장 나은 단순 기준"); a.scatter(z.lgb, y, color=B, s=70, label="12차 묶음 모델"); a.set_title(nm, loc="left"); a.set_xlabel("MAPE(%)"); a.set_yticks(y, [f"{k} ({n}줄)" for k, n in zip(z.kind, z.series)]); a.set_xlim(0)
    ax[0].legend(frameon=False, fontsize=9); save(f, out, "09_expand")

    w = pd.read_csv(OUT / "band12.csv"); w = w[w.target.isin(["D7", "D30", "A30", "NM", "M3", "M6"])]
    t = w.pivot(index="item", columns="target", values="cover80_pct").loc[list(SIX), ["D7", "D30", "A30", "NM", "M3", "M6"]]
    f, a = plt.subplots(figsize=(8.5, 4)); a.grid(False)
    a.imshow(-np.abs(t - 80), cmap="Blues", vmin=-40, vmax=8, aspect="auto")
    for i in range(6):
        for j in range(6):
            v_ = t.iloc[i, j]; a.text(j, i, f"{v_:.0f}%", ha="center", va="center", color="white" if abs(v_ - 80) < 14 else K, fontweight="bold" if 75 <= v_ <= 85 else "normal")
    a.set_xticks(range(6), ["7일", "30일", "30일 평균", "다음 달", "3개월", "6개월"]); a.set_yticks(range(6), [KO[i] for i in t.index]); a.set_title("80% 범위 안에 실제 값이 든 비율(진할수록 80%에 가까움)", loc="left", fontsize=12); save(f, out, "10_interval")
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
