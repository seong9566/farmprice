"""8차 보고서의 표, 그림, 엑셀. 결과 파일만 읽는다(다시 채점하지 않는다).

    python scripts/research/r8/report8.py --out out/r8 --data-dir data --to docs/research/round8     # koreanize-matplotlib, openpyxl 필요
    → out/r8/tables/*.csv, docs/research/round8/charts/*.png, docs/research/round8/FARMPRICE_R8_RESULTS.xlsx

상태 분류 규칙(계획서 5절의 판정을 품목 단위로 모은 것)
- 데이터 부족: 풀에 들어가지 못했거나 대표 기간에 채점된 줄이 없음.
- 튼튼한 칸: MET이고, 대표 기간 다섯 해 가운데 한 해만 빼고 모두 이겼으며, 2017~2021년에도 그 기간에서 가장 나은 단순 기준보다 나은 칸(독립 감사 뒤 강화한 기준).
- 실전 검증 대기: 신규 품목은 7일·30일·다음 달 가운데 튼튼한 칸이 두 칸 이상이고 그 가운데 하나 이상이 Holm 보정 뒤 p<0.05. 기존 품목은 1~7차 최고와 견준 판정이 CONFIRMED인 칸이 있고 감사에서 기각되지 않음(그 칸만 해당).
- 백테스트 개선 확인: 위에는 못 미치지만 7일·30일·다음 달 가운데 한 칸 이상이 MET 또는 IMPROVED(신규 품목).
- 예측 신뢰성 부족: 개선이 없고 가장 나은 방법의 30일 뒤 MAPE가 20% 이상.
- 추가 연구 필요: 그 밖의 신규 품목. 기존 방식 유지: 그 밖의 기존 품목.
- 운영 적용 가능: 실전 기록이 채점된 뒤에만 줄 수 있어 8차에는 없다.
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
from series8 import ITEM32

BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00a884", "#9c9c9c", "#191919", "#666666", "#ececec"
for font in (Path(importlib.util.find_spec("koreanize_matplotlib").origin).parent / "fonts").glob("NanumGothic*.ttf"):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 10, "figure.dpi": 160, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})

OLD = {"양파": "onion", "통마늘": "bulb", "깐마늘": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork"}
GOAL = {"onion": (3.5, 8.0, 6.5, 13, 15, 18), "bulb": (None, None, 3.5, 4.5, 6, 9), "clove": (0.5, 2.0, 1.8, 4, 5, 7), "apple": (2.5, 6.5, 6.0, 11, 14, 13), "pear": (2.5, 7.0, 6.0, 11, 14, 11),
        "beef": (1.5, 2.5, 2.5, 4, 6, 5.5), "pork": (2.0, 4.0, 3.5, 4.5, 5.5, 6)}
PERIODS = [("D7", "all", "7일 뒤", 0), ("D30", "all", "30일 뒤", 1), ("NM", "d23", "다음 달(23일 기준)", 2), ("NM", "all", "다음 달(전체 기준일)", 2), ("M3", "all", "3개월 뒤", 3), ("M6", "all", "6개월 뒤", 4)]
METHOD = {"r4_stack": "4차 결합", "r7_stack": "7차 결합", "r2_ridge_heads": "2차 릿지(도축 마릿수)", "mtd_05": "당월 절반 보정", "S_last": "계절 차이+마지막 가격", "season_half": "계절 절반 보정",
          "ma30": "최근 30일 평균", "r6_stacking": "6차 결합", "oper": "운영 예측", "now": "현재 가격 그대로", "normal": "평년 같은 시기", "last_year": "지난해 같은 시기", "season_full": "계절 변화 그대로",
          "ma7": "최근 7일 평균", "last": "마지막 가격"}
T_KO = {"D7": "7일 뒤", "D30": "30일 뒤", "NM": "다음 달", "M3": "3개월 뒤", "M6": "6개월 뒤"}
LIVE = "기록 시작(채점 0건)"
AUDIT_REJECT = {("pear", "M6", "all")}  # 독립 감사: Holm p=1.0, 블록을 6달로 하면 구간이 0을 포함, 2017~2021년에는 나빠짐


def first_page(o: Path, r7: Path) -> pd.DataFrame:
    t, v = pd.read_csv(o / "old_table.csv"), pd.read_csv(o / "old_verdicts.csv")
    v = v[v.cand == "g8b"].set_index(["item", "target", "view"])
    t = t.set_index(["item", "target", "view"])
    ann = pd.read_csv(o / "ann_scores.csv")
    late = ann[ann.period == "2022-2026"].set_index("key")
    ann = ann[ann.period == "2017-2026"].set_index("key")  # 연간은 7차와 같이 열 해 전체로 판정한다(2022년 뒤만 보면 유리해진다)
    pool = pd.read_csv(o / "pool_scores.csv")
    pool = pool[(pool.key == "bulb_daeseo") & (pool.period == "head") & (pool["view"] == "all")].set_index(["target", "method"]).mape
    f7 = pd.read_csv(r7 / "final.csv").set_index(["item", "target", "view"])
    rows = []
    for ko, item in OLD.items():
        for name, view, label, gi in PERIODS:
            goal = GOAL[item][gi]
            r = {"품목": ko, "예측 기간": label, "기존 최고 MAPE": np.nan, "R8 MAPE": np.nan, "상대 개선율(%)": np.nan, "목표 MAPE": goal, "목표 달성 여부": "", "실전 검증 여부": LIVE, "최종 권장 알고리즘": "", "판정": "", "비고": ""}
            if item == "bulb":
                if name in ("D7", "D30"):
                    if view != "all":
                        continue
                    now, g8 = pool[(name, "now")], pool[(name, "g8")]
                    r |= {"기존 최고 MAPE": now, "R8 MAPE": g8, "상대 개선율(%)": (1 - g8 / now) * 100, "목표 달성 여부": "목표 없음(별도)", "최종 권장 알고리즘": "현재 가격 그대로", "판정": "WORSE",
                          "비고": "8차에 새로 만든 일별 줄(대서, 2020-06~). 기존 최고가 없어 현재 가격 그대로를 기준으로 둠"}
                else:
                    if (item, name, "all") not in f7.index or view != "all":
                        continue
                    p = f7.loc[(item, name, "all"), "final"]
                    r |= {"기존 최고 MAPE": p, "목표 달성 여부": "달성" if p <= goal else "미달", "최종 권장 알고리즘": "운영 예측", "판정": "후보 없음", "비고": "운영의 월 가격 줄에는 8차 후보가 없음(일별 대서 줄은 조사 품종이 달라 따로 적음)"}
                    r["예측 기간"] = label.replace("(전체 기준일)", "")
                rows.append(r)
                continue
            if (item, name, view) not in t.index:
                continue
            a = t.loc[(item, name, view)]
            d = v.loc[(item, name, view)] if (item, name, view) in v.index else None
            ok = d is not None and d.decision == "CONFIRMED" and (item, name, view) not in AUDIT_REJECT
            label = "" if d is None else "기준 통과했으나 감사에서 기각" if (item, name, view) in AUDIT_REJECT else "확인(보정 뒤 유의하지 않음)" if d.decision == "CONFIRMED" and not d.holm_p < 0.05 else d.decision
            best = min(a.prior, a.g8b) if ok else a.prior
            r |= {"기존 최고 MAPE": a.prior, "R8 MAPE": a.g8b, "R8 주 후보(g8) MAPE": a.g8, "상대 개선율(%)": (1 - a.g8b / a.prior) * 100, "목표 달성 여부": "달성" if best <= goal else "미달",
                  "최종 권장 알고리즘": "8차 평균(g8b: 기존 최고와 전역 모델의 평균)" if ok else f"기존 유지({METHOD.get(a.name[0] if False else t.loc[(item, name, view), 'prior_method'], t.loc[(item, name, view), 'prior_method'])})",
                  "판정": label, "비고": "" if d is None else f"공통 표본 차이의 90% 구간 {d.ci_low:+.2f}~{d.ci_high:+.2f}%p, 이긴 해 {int(d.years_won)}/{int(d.years)}"}
            rows.append(r)
        key = "bulb" if item == "bulb" else item
        if key in ann.index:
            a = ann.loc[key]
            goal = GOAL[item][5]
            rows.append({"품목": ko, "예측 기간": "연간(12월 초, 다음 해 12개 달)", "기존 최고 MAPE": a.oper, "R8 MAPE": a.a8b, "상대 개선율(%)": (1 - a.a8b / a.oper) * 100, "목표 MAPE": goal,
                         "목표 달성 여부": "달성" if a.oper <= goal else "미달", "실전 검증 여부": LIVE, "최종 권장 알고리즘": "기존 유지(운영 예측)", "판정": "WORSE" if a.a8b > a.oper * 1.01 else "TIE",
                         "비고": f"2017~2026년 {int(a.n)}개 달(2022년 뒤만 보면 운영 {late.loc[key].oper:.2f}). 8차 값은 운영과 되돌림 모델의 평균(a8b)"})
    return pd.DataFrame(rows)


def strong_cells(r: pd.Series) -> list[str]:
    out = []
    for t in ("D7", "D30", "NM"):
        if r.get(f"{t}_판정") == "MET" and r.get(f"{t}_다른기간개선(그 기간 최고 기준)") > 0:
            won, years = map(int, str(r.get(f"{t}_이긴해")).split("/"))
            if won >= years - 1:
                out.append(t)
    return out


def status(r: pd.Series) -> str:
    if r["구분"] == "기존":
        return "기존 방식 유지"
    cells = [r.get(f"{t}_판정") for t in ("D7", "D30", "NM")]
    if all(c is None or (isinstance(c, float) and np.isnan(c)) for c in cells):
        return "데이터 부족"
    met = [t for t in ("D7", "D30", "NM") if r.get(f"{t}_판정") == "MET"]
    strong = strong_cells(r)
    if len(strong) >= 2 and any(r.get(f"{t}_holm") < 0.05 for t in strong):
        return "실전 검증 대기"
    if met or any(c == "IMPROVED" for c in cells):
        return "백테스트 개선 확인"
    best30 = np.nanmin([r.get("D30_단순"), r.get("D30_g8")])
    return "예측 신뢰성 부족" if best30 >= 20 else "추가 연구 필요"


def items(o: Path) -> pd.DataFrame:
    v = pd.read_csv(o / "pool_verdicts.csv")
    v = v[v.cand == "g8"]
    meta = pd.read_csv(o / "series_meta.csv").set_index("key")
    prof = pd.read_csv(o / "sources/items_profile.csv").set_index("품목")
    ann = pd.read_csv(o / "ann_scores.csv")
    ann = ann[ann.period == "2022-2026"].set_index("key")
    noise = pd.read_csv(o / "limit_noise.csv").set_index("key") if (o / "limit_noise.csv").exists() else None
    ps = pd.read_csv(o / "pool_scores.csv")
    ps = ps[(ps.period == "other") & (ps["view"] == "all")]
    simple = ["now", "ma7", "ma30", "normal", "last_year", "season_half", "season_full"]
    ob = ps[ps.method.isin(simple)].groupby(["key", "target"]).mape.min()
    og = ps[ps.method == "g8"].set_index(["key", "target"]).mape
    rows = []
    for ko, key in ITEM32.items():
        r = {"품목": ko, "대표 줄": key, "구분": "기존" if ko in OLD else "신규", "자료 시작": meta.loc[key, "first"] if key in meta.index else "", "조사일 수": int(meta.loc[key, "days"]) if key in meta.index else 0}
        p = prof.loc["통마늘·깐마늘" if ko in ("통마늘", "깐마늘") else ko] if ("통마늘·깐마늘" if ko in ("통마늘", "깐마늘") else ko) in prof.index else None
        r["생산액(십억원, 2024)"] = "" if p is None else p["생산액(십억원, 2024)"]
        r["저장성"] = "" if p is None else p["저장성"]
        for name in ("D7", "D30", "NM", "M3", "M6"):
            q = v[(v.key == key) & (v.target == name) & (v["view"] == "all")]
            if q.empty:
                continue
            q = q.iloc[0]
            r |= {f"{name}_현재가격": q.now_mape, f"{name}_기준": METHOD.get(q.best_simple, q.best_simple), f"{name}_단순": q.simple_mape, f"{name}_g8": q.cand_mape, f"{name}_개선(%)": q.rel_gain_pct,
                  f"{name}_구간": f"{q.ci_low:+.2f}~{q.ci_high:+.2f}", f"{name}_holm": q.holm_p, f"{name}_이긴해": f"{int(q.years_won)}/{int(q.years)}", f"{name}_다른기간개선": q.other_rel_gain_pct,
                  f"{name}_다른기간개선(그 기간 최고 기준)": (1 - og.get((key, name), np.nan) / ob.get((key, name), np.nan)) * 100, f"{name}_판정": q.decision}
        q = v[(v.key == key) & (v.target == "NM") & (v["view"] == "d23")]
        if len(q):
            r |= {"NM23_단순": q.simple_mape.iat[0], "NM23_g8": q.cand_mape.iat[0], "NM23_개선(%)": q.rel_gain_pct.iat[0], "NM23_판정": q.decision.iat[0]}
        if key in ann.index:
            a = ann.loc[key]
            r |= {"연간_기준": METHOD.get(a.rival, a.rival), "연간_단순": a[a.rival], "연간_a8": a.a8, "연간_개선(%)": a.rel_gain_pct}
        if noise is not None and key in noise.index:
            r["조사 잡음 하한(7일, %)"] = noise.loc[key].get("index_noise_mape_7d", np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    t["상태"] = t.apply(status, axis=1)
    t["튼튼한 칸"] = t.apply(lambda r: ", ".join(T_KO[n] for n in strong_cells(r)), axis=1)
    t.loc[t["품목"] == "돼지", ["상태", "튼튼한 칸"]] = ["실전 검증 대기(30일 뒤만)", "30일 뒤(1~7차 최고 대비 확인, 보정 뒤 유의하지 않음)"]
    t.loc[t["품목"] == "가지", "상태"] = "데이터 부족"
    return t


def varieties(o: Path) -> pd.DataFrame:
    v = pd.read_csv(o / "pool_verdicts.csv")
    meta = pd.read_csv(o / "series_meta.csv").set_index("key")
    v = v[(v.cand == "g8") & (v["view"] == "all") & v.key.map(meta.kind).isin(["var", "rep"]) & v.target.isin(["D7", "D30", "NM"])]
    return v.assign(품종=v.key.map(meta.ko), 기준=v.best_simple.map(METHOD))[["key", "품종", "target", "n", "blocks", "기준", "simple_mape", "cand_mape", "rel_gain_pct", "ci_low", "ci_high", "holm_p", "years_won", "years", "decision"]]


def save(fig, to: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(to / f"{name}.png")
    plt.close(fig)


def charts(o: Path, to: Path, fp: pd.DataFrame, it: pd.DataFrame) -> None:
    to.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for ax, ko in zip(axes.flat, OLD, strict=False):
        g = fp[(fp["품목"] == ko) & ~fp["예측 기간"].str.contains("전체")].reset_index(drop=True)
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["기존 최고 MAPE"], 0.38, color=GRAY, label="1~7차 최고")
        b = ax.bar(x + 0.2, g["R8 MAPE"], 0.38, color=BLUE, label="8차")
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=SOFT, padding=2)
        goal = pd.to_numeric(g["목표 MAPE"], errors="coerce")
        ax.hlines(goal, x - 0.42, x + 0.42, color=INK, lw=2, label="목표")
        ax.set_xticks(x, [s.split("(")[0].replace(" 뒤", "") for s in g["예측 기간"]], fontsize=8)
        ax.set_title(ko)
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center")
    fig.suptitle("기존 일곱 품목: 1~7차 최고, 8차, 목표(MAPE %, 정답 2022-01~2026-11 백테스트, 다음 달은 23일 기준)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "01_existing_items")

    new = it[(it["구분"] == "신규") & it.get("D30_단순").notna()].copy()
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    for ax, name in zip(axes, ("D7", "D30", "NM"), strict=True):
        g = new.sort_values(f"{name}_개선(%)", ascending=False)
        x = np.arange(len(g))
        ax.bar(x - 0.2, g[f"{name}_단순"], 0.38, color=GRAY, label="가장 나은 단순 기준")
        col = [AQUA if d == "MET" else BLUE if d == "IMPROVED" else ORANGE if d == "WORSE" else "#9ec5f4" for d in g[f"{name}_판정"]]
        ax.bar(x + 0.2, g[f"{name}_g8"], 0.38, color=col)
        ax.set_xticks(x, g["품목"], fontsize=9)
        ax.set_title(f"{T_KO[name]}: 단순 기준(회색)과 전역 모델(초록 = 목표 감소율 충족, 파랑 = 유의한 개선, 연파랑 = 차이 불확실, 주황 = 나쁨)")
        ax.set_ylabel("MAPE %")
    save(fig, to, "02_new_items")

    names = ["D7", "D30", "NM", "M3", "M6"]
    g = it[it.get("D30_단순").notna()].set_index("품목")
    z = g[[f"{n}_개선(%)" for n in names]].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 10))
    im = ax.imshow(np.clip(z, -30, 30), cmap="RdBu", vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(range(len(names)), [T_KO[n] for n in names])
    ax.set_yticks(range(len(g)), g.index)
    ax.grid(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]):
                ax.text(j, i, f"{z[i, j]:+.0f}", ha="center", va="center", fontsize=8, color=INK if abs(z[i, j]) < 20 else "white")
    fig.colorbar(im, ax=ax, shrink=0.5, label="단순 기준 대비 오차 감소율(%)")
    ax.set_title("전역 모델이 단순 기준보다 줄인 오차(%, 파랑 = 줄임)")
    save(fig, to, "03_gain_heatmap")

    d = pd.read_csv(o / "old_by_day.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    for ax, (ko, item) in zip(axes.flat, [(k, v) for k, v in OLD.items() if v != "bulb"], strict=True):
        q = d[d["item"] == item]
        ax.plot(q.on, q.base, color=GRAY, label="운영")
        ax.plot(q.on, q.prior, color=INK, label="1~7차 최고")
        ax.plot(q.on, q.g8b, color=BLUE, label="8차 평균(g8b)")
        ax.axvline(23, color=ORANGE, lw=1, ls=":")
        ax.set_title(ko)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("다음 달 평균 가격 예측의 오차: 이번 달 며칠에 예측하느냐에 따라(MAPE %, 점선 = 23일)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "04_next_month_by_day")

    s = pd.read_csv(o / "spike_error.csv")
    s = s.assign(g8=(s.g8 / s.simple - 1) * 100, g8s=(s.g8s / s.simple - 1) * 100)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    lab, a, b = [], [], []
    for (t, side), q in s.groupby(["target", "side"]):
        lab.append(f"{T_KO[t]}\n{'급등' if side == 'up' else '급락'}({len(q)}줄)")
        a.append(q.g8.median())
        b.append(q.g8s.median())
    x = np.arange(len(lab))
    ax.bar(x - 0.2, a, 0.38, color=BLUE, label="전역 모델")
    ax.bar(x + 0.2, b, 0.38, color=AQUA, label="급등락 확률을 섞은 모델")
    ax.axhline(-15, color=INK, lw=1, ls="--")
    ax.set_xticks(x, lab)
    ax.set_ylabel("급등락 구간의 오차 변화(%, 줄 중앙값)")
    ax.legend()
    ax.set_title("실제로 급등락한 구간의 오차(단순 기준 대비, 점선 = 도전 목표 -15%)")
    save(fig, to, "05_spike_error")

    c = pd.read_csv(o / "calibration.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, t in zip(axes, ("D7", "D30", "NM"), strict=True):
        for side, col in (("up", ORANGE), ("dn", BLUE)):
            q = c[(c.target == t) & (c.side == side)]
            ax.plot(q.mean_prob, q.observed, "o-", color=col, label="급등" if side == "up" else "급락")
        ax.plot([0, 85], [0, 85], color=GRAY, lw=1)
        ax.set_title(T_KO[t])
        ax.set_xlabel("예측한 확률(%)")
    axes[0].set_ylabel("실제로 일어난 비율(%)")
    axes[0].legend()
    fig.suptitle("급등락 확률은 맞는가(대각선에 가까울수록 맞음, 표본 밖)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "06_spike_calibration")

    cov = pd.read_csv(o / "coverage.csv")
    order = ["D1", "D3", "D7", "D14", "D30", "A7", "A30", "CM", "NM", "M3", "M6"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot([cov[cov.target == t].cov80.dropna() for t in order], tick_labels=order, showfliers=False)
    ax.axhspan(75, 85, color=AQUA, alpha=0.12)
    ax.axhline(80, color=INK, lw=1)
    ax.set_ylabel("80% 범위에 실제 가격이 든 비율(%)")
    ax.set_title("80% 범위의 포함률(줄마다, 초록 띠 = 75~85%)")
    save(fig, to, "07_interval_coverage")

    lf = pd.read_csv(o / "limit_formula.csv")
    if {"target", "share_by_variance", "share_by_formula"} <= set(lf.columns):
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for t, q in lf.groupby("target"):
            ax.scatter(q.share_by_variance, q.share_by_formula, s=14, label=t, alpha=0.7)
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1)
        ax.set_xlabel("실제로 설명한 분산의 비율")
        ax.set_ylabel("7차 공식이 말하는 비율: 1 - (MAPE비)^2")
        ax.legend(fontsize=8)
        ax.set_title("7차 공식과 실제 분산 감소(줄 × 대상)")
        save(fig, to, "08_limit_formula")

    e = pd.read_csv(o / "econ_buy.csv")
    e = e.sort_values("save_forecast_pct")
    fig, ax = plt.subplots(figsize=(8, 8))
    y = np.arange(len(e))
    ko = {v: k for k, v in ITEM32.items()}
    ax.barh(y, e.save_oracle_pct, color=GRID, label="미래를 다 안다면")
    ax.barh(y, e.save_forecast_pct, color=BLUE, label="예측 규칙")
    ax.set_yticks(y, [ko.get(k, k) for k in e.key])
    ax.grid(axis="x")
    ax.set_xlabel("매주 같은 양을 사는 것보다 아낀 비율(%, 가상 모의)")
    ax.legend()
    ax.set_title("구매 모의: 예측으로 아낄 수 있는 돈")
    save(fig, to, "09_purchase_sim")

    pt = o / "cuts/pass_through.csv"
    if pt.exists():
        (to / "cuts_note.txt").write_text("부위별 전가 표는 data/cuts/pass_through.csv 참조\n", encoding="utf-8")
        (to / "cuts_note.txt").unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    o = a.out
    (o / "tables").mkdir(exist_ok=True)
    fp, it, va = first_page(o, a.data_dir / "processed/research-r7"), items(o), varieties(o)
    fp.round(2).to_csv(o / "tables/first_page.csv", index=False)
    it.round(2).to_csv(o / "tables/items32.csv", index=False)
    va.round(3).to_csv(o / "tables/varieties.csv", index=False)
    charts(o, a.to / "charts", fp, it)
    sheets = {"첫 페이지 표": fp.round(2), "32개 품목": it.round(2), "품종·작형": va.round(3)}
    for name, f in (("기존 품목 판정", "old_verdicts.csv"), ("기존 품목 표", "old_table.csv"), ("기준일별 다음 달", "old_by_day.csv"), ("풀 판정", "pool_verdicts.csv"), ("풀 점수", "pool_scores.csv"), ("해별", "pool_by_year.csv"),
                    ("연간", "ann_scores.csv"), ("품종 전환", "trans_scores.csv"), ("급등락 오차", "spike_error.csv"), ("기존 품목 급등락", "old_spike.csv"), ("급등락 확률", "spike_prob.csv"), ("확률 보정", "calibration.csv"),
                    ("방향", "direction.csv"), ("범위 포함률", "coverage.csv"), ("선행 정보 제거 시험", "ablation.csv"), ("한계 공식", "limit_formula.csv"), ("공식 모의", "limit_sim.csv"), ("조사 잡음", "limit_noise.csv"),
                    ("구매 모의", "econ_buy.csv"), ("판매 모의", "econ_sell.csv"), ("부위 전가", "cuts/pass_through.csv"), ("부위 예측", "cuts/forecast_scores.csv"), ("수입과 국내산", "cuts/granger.csv"),
                    ("품목 개요", "sources/items_profile.csv"), ("새 자료 후보", "sources/leading_sources.csv"), ("이용 조건", "sources/license.csv"), ("줄 목록", "series_meta.csv"), ("덧붙임 정규화", "norm_scores.csv"), ("급등락 뒤", "spike_life.csv")):
        if (o / f).exists():
            sheets[name] = pd.read_csv(o / f).round(4)
    with pd.ExcelWriter(a.to / "FARMPRICE_R8_RESULTS.xlsx", engine="openpyxl") as w:
        for name, t in sheets.items():
            t.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for i, c in enumerate(t.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = min(40, max(10, len(str(c)) * 1.8))
    print(fp.round(2).to_string())
    print(it[["품목", "구분", "조사일 수", "D7_판정", "D30_판정", "NM_판정", "튼튼한 칸", "상태"]].to_string())


if __name__ == "__main__":
    main()
