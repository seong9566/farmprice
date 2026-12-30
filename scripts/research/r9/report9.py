"""9차 보고서의 표, 그림, 엑셀. 결과 파일만 읽는다(다시 채점하지 않는다).

    python scripts/research/r9/report9.py --work out/r9 --r8 out/r8 --data-dir data --to docs/research/round9     # tables/*.csv, charts/*.png, FARMPRICE_R9_RESULTS.xlsx

근거의 신뢰 수준(실전 채점이 없으므로 가장 높은 단계는 아직 아무 칸에도 줄 수 없다)
  강함    오차가 작고, 90% 구간이 0 아래, 해의 과반에서 이기고, Holm 보정 p < 0.05
  보통    위에서 Holm 만 빠진 것
  약함    오차는 1% 넘게 작지만 구간이 0을 포함
  없음    같거나 나쁨
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8")]
from report8 import AQUA, BLUE, GRAY, INK, METHOD, ORANGE, SOFT, save
from series8 import ITEM32

OLD = {"양파": "onion", "통마늘": "bulb", "깐마늘": "clove", "사과": "apple", "배": "pear", "한우": "beef", "돼지": "pork"}
COLS = [("D7", "all", "7일 뒤"), ("D30", "all", "30일 뒤"), ("NM", "d23", "다음 달(23일 기준)"), ("M3", "all", "3개월 뒤"), ("M6", "all", "6개월 뒤"), ("ANN", "all", "연간")]
GOAL = {"onion": (3.5, 8, 6.5, 13, 15, 18), "bulb": (0.5, 1.8, 3.5, 4.5, 6, 9), "clove": (0.5, 2, 1.8, 4, 5, 7), "apple": (2.5, 6.5, 6, 11, 14, 13), "pear": (2.5, 7, 6, 11, 14, 11), "beef": (1.5, 2.5, 2.5, 4, 6, 5.5), "pork": (2, 4, 3.5, 4.5, 5.5, 6)}
NEWGOAL = {"토마토": (7, 11, 10), "오이": (12, 15, 11), "수박": (5, 9, 7), "쪽파": (8, 17, 12), "시금치": (9, 17, 11), "배추": (7, 15, 12), "무": (8, 14, 11), "대파": (7, 12, 9), "방울토마토": (5, 9, 9), "감자": (3.5, 6, 5), "고구마": (2.5, 5, 4.5)}
NAMES = METHOD | {"prior": "1~7차 최고 결합", "g8": "8차 전역 모델", "g8b": "8차 평균", "base": "운영 예측", "r7_served": "7차 결합", "g8s": "8차 급등락 반영", "lgbm": "8차 나무 모델", "ridge": "8차 릿지", "krid": "품목별 릿지"}
SHORT = {"D7": "7일", "D30": "30일", "NM": "다음 달", "M3": "3개월", "M6": "6개월", "ANN": "연간"}


def trust(r) -> str:
    if r.decision == "CONFIRMED":
        return "강함(백테스트)" if r.holm_p < 0.05 else "보통(백테스트)"
    return "약함" if r.decision == "BETTER" else "없음"


def advise(r, model: str) -> str:
    if r.decision == "CONFIRMED":
        return model
    return f"{model}, 실전 관찰" if r.decision == "BETTER" and getattr(r, "dev_better", False) else f"기존 유지({NAMES.get(r.best, r.best)})"


def row(ko, label, r, goal, model, note="") -> dict:
    fin = np.isfinite(goal)
    return {"품목": ko, "예측 기간": label, "R1~R8 최고 MAPE": r.best_mape, "R9 MAPE": r.r9_mape, "절대 개선폭(%p)": r.best_mape - r.r9_mape, "상대 개선율(%)": (1 - r.r9_mape / r.best_mape) * 100, "목표 MAPE": goal,
            "목표 달성 여부": "" if not fin else "R9 달성" if r.r9_mape <= goal else "기존 모델만 달성" if r.best_mape <= goal else "미달", "기존 모델의 목표 달성": "" if not fin else "달성" if r.best_mape <= goal else "미달", "근거의 신뢰 수준": trust(r),
            "실전 채점 건수": 0, "최종 권장 모델": advise(r, model), "기존 최고 방법": NAMES.get(r.best, r.best), "90% 구간": f"{r.ci_low:+.2f}~{r.ci_high:+.2f}", "Holm p": r.holm_p, "이긴 해": f"{int(r.years_won)}/{int(r.years)}", "비고": note}


def old_page(w: Path, r8: Path, data: Path) -> pd.DataFrame:
    o = pd.read_csv(w / "head_old.csv")
    dev = pd.read_csv(w / "dev_old.csv").set_index(["item", "target", "view", "cand"])
    ch = pd.read_csv(w / "choice9.csv").set_index(["item", "target"]).choice
    pool = pd.read_csv(w / "head_pool.csv")
    pdev = pd.read_csv(w / "dev_pool.csv").set_index(["key", "target", "view"])
    ann = pd.read_csv(r8 / "ann_scores.csv")
    ann = ann[ann.period == "2017-2026"].set_index("key")
    f7 = pd.read_csv(data / "processed/research-r7/final.csv").set_index(["item", "target", "view"]).final
    rows = []
    for ko, item in OLD.items():
        for i, (t, view, label) in enumerate(COLS):
            goal = GOAL[item][i]
            if t == "ANN":
                a = ann.loc[item]
                rows.append({"품목": ko, "예측 기간": label, "R1~R8 최고 MAPE": a.oper, "R9 MAPE": np.nan, "목표 MAPE": goal, "목표 달성 여부": "기존 모델만 달성" if a.oper <= goal else "미달", "기존 모델의 목표 달성": "달성" if a.oper <= goal else "미달", "근거의 신뢰 수준": "없음",
                             "실전 채점 건수": 0, "최종 권장 모델": "기존 유지(운영 예측)", "기존 최고 방법": "운영 예측", "비고": "개발 기간에서 운영 예측을 이긴 결합이 없어 9차 후보를 내지 않음"})
                continue
            if item == "bulb":
                q = pool[(pool.key == "bulb_daeseo") & (pool.target == t) & (pool["view"] == view)]
                if t in ("D7", "D30") and len(q):
                    r = q.iloc[0].copy()
                    r["dev_better"] = False
                    rows.append(row(ko, label, r, goal, "9차 결합(r9)", "대서 일별 줄(2020-06~)"))
                else:
                    p = f7.get((item, t, "all"))
                    rows.append({"품목": ko, "예측 기간": label, "R1~R8 최고 MAPE": p, "R9 MAPE": np.nan, "목표 MAPE": goal, "목표 달성 여부": "기존 모델만 달성" if p <= goal else "미달", "기존 모델의 목표 달성": "달성" if p <= goal else "미달", "근거의 신뢰 수준": "없음", "실전 채점 건수": 0,
                                 "최종 권장 모델": "기존 유지(운영 예측)", "기존 최고 방법": "운영 예측", "비고": "운영의 월 가격 줄(월 1회 갱신, 23일 기준 구분 없음). 9차 후보는 일별 대서 줄에만 있어 따로 적음"})
                continue
            c = ch.get((item, t), "r9b")
            q = o[(o["item"] == item) & (o.target == t) & (o["view"] == view) & (o.cand == c)]
            if q.empty:
                continue
            r = q.iloc[0].copy()
            k = (item, t, view, c)
            r["dev_better"] = k in dev.index and dev.loc[k, "r9_mape"] < dev.loc[k, "best_mape"] * 0.99
            rows.append(row(ko, label, r, goal, {"r9": "9차 결합(r9)", "r9b": "9차 결합과 기존 최고의 평균(r9b)"}[c], "" if r.covered_pct > 99 else f"9차 값이 있는 날 {r.covered_pct:.0f}%, 나머지는 기존 값"))
    del pdev
    return pd.DataFrame(rows)


def new_page(w: Path) -> pd.DataFrame:
    p, dev = pd.read_csv(w / "head_pool.csv"), pd.read_csv(w / "dev_pool.csv").set_index(["key", "target", "view"])
    rows = []
    for ko, key in ITEM32.items():
        if ko in OLD:
            continue
        for i, (t, view, label) in enumerate(COLS[:5]):
            q = p[(p.key == key) & (p.target == t) & (p["view"] == view)]
            if q.empty:
                continue
            r = q.iloc[0].copy()
            goal = NEWGOAL[ko][i] if ko in NEWGOAL and i < 3 else r.best_mape * 0.9
            k = (key, t, view)
            r["dev_better"] = k in dev.index and dev.loc[k, "r9_mape"] < dev.loc[k, "best_mape"] * 0.99
            rows.append({**row(ko, label, r, goal, "9차 결합(r9)"), "목표의 뜻": "지시문 숫자" if ko in NEWGOAL and i < 3 else "R8 최고보다 10% 감소", "단순 기준 최고": r.simple_mape, "단순 기준": NAMES.get(r.simple, r.simple), "8차 전역 모델": r.g8_mape, "품목별 릿지": r.krid_mape})
    return pd.DataFrame(rows)


def varieties(w: Path, r8: Path) -> pd.DataFrame:
    p = pd.read_csv(w / "head_pool.csv")
    meta = pd.read_csv(r8 / "series_meta.csv").set_index("key")
    rep = set(ITEM32.values())
    p = p[~p.key.isin(rep) & (((p["view"] == "all") & p.target.isin(["D7", "D30", "M3"])) | ((p["view"] == "d23") & (p.target == "NM")))]
    return p.assign(품종=p.key.map(meta.ko), 기존최고=p.best.map(lambda x: NAMES.get(x, x)), 신뢰=p.apply(trust, axis=1))[["key", "품종", "target", "n", "blocks", "기존최고", "best_mape", "r9_mape", "gain_pp", "gain_pct", "ci_low", "ci_high", "holm_p", "years_won", "years", "decision", "신뢰"]]


def bars(ax, x, a, b, goal, labels):
    ax.bar(x - 0.2, a, 0.38, color=GRAY, label="1~8차 최고")
    h = ax.bar(x + 0.2, b, 0.38, color=BLUE, label="9차")
    ax.bar_label(h, [f"{v:.1f}" if np.isfinite(v) else "" for v in b], fontsize=8, color=SOFT, padding=2)
    ax.hlines(goal, x - 0.42, x + 0.42, color=INK, lw=2, label="목표")
    ax.set_xticks(x, labels, fontsize=8)


def charts(w: Path, to: Path, fp: pd.DataFrame, new: pd.DataFrame) -> None:
    to.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for ax, ko in zip(axes.flat, OLD, strict=False):
        g = fp[fp["품목"] == ko]
        bars(ax, np.arange(len(g)), g["R1~R8 최고 MAPE"], g["R9 MAPE"].to_numpy(float), g["목표 MAPE"], [s.split("(")[0].replace(" 뒤", "") for s in g["예측 기간"]])
        ax.set_title(ko)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.suptitle("기존 일곱 품목: 1~8차 최고, 9차, 목표(MAPE %, 정답 2022-01~2026-11 백테스트)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "01_existing_items")
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    for ax, (_, _, label) in zip(axes, COLS[:3], strict=True):
        g = new[new["예측 기간"] == label].sort_values("상대 개선율(%)", ascending=False)
        bars(ax, np.arange(len(g)), g["R1~R8 최고 MAPE"], g["R9 MAPE"].to_numpy(float), g["목표 MAPE"], g["품목"])
        ax.set_title(f"{label}(상대 개선율이 큰 순서)")
        ax.set_ylabel("MAPE %")
    axes[0].legend(ncols=3)
    save(fig, to, "02_new_items")
    allp = pd.concat([fp, new])
    z = allp.pivot_table(index="품목", columns="예측 기간", values="상대 개선율(%)", sort=False)[[c[2] for c in COLS[:5]]]
    fig, ax = plt.subplots(figsize=(7.5, 10))
    im = ax.imshow(np.clip(z, -20, 20), cmap="RdBu", vmin=-20, vmax=20, aspect="auto")
    ax.set_xticks(range(5), ["7일", "30일", "다음 달\n(23일)", "3개월", "6개월"])
    ax.set_yticks(range(len(z)), z.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(z.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8, color=INK if abs(v) < 14 else "white")
    fig.colorbar(im, ax=ax, shrink=0.5, label="1~8차 최고 대비 오차 감소율(%)")
    ax.set_title("9차가 1~8차 최고보다 줄인 오차(%, 파랑 = 줄임)")
    save(fig, to, "03_gain_heatmap")
    if (w / "arrive_scores.csv").exists():
        s = pd.read_csv(w / "outlook_check.csv")
        s = s[(s.k == 0) & (s["item"] != "전체")].sort_values("corr")
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(range(len(s)), s["corr"], color=[BLUE if v > 0 else ORANGE for v in s["corr"]])
        ko = pd.read_csv(w / "definition9.csv").set_index("key").ko.to_dict() | {v: k for k, v in ITEM32.items()}
        ax.set_yticks(range(len(s)), [ko.get(k, k) for k in s["item"]])
        ax.grid(axis="x")
        ax.set_title("농업관측 월보의 출하 전망과 가락시장 실제 반입(전년 대비)의 순위상관")
        save(fig, to, "04_outlook_vs_volume")
    v = w / "supply_value.csv"
    if v.exists():
        s = pd.read_csv(v)
        s = s[(s.target == "D7") & s.key.isin(ITEM32.values())].sort_values("gain_pct")
        ko = {v: k for k, v in ITEM32.items()}
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(range(len(s)), s.gain_pct, color=AQUA)
        ax.set_yticks(range(len(s)), [ko[k] for k in s.key])
        ax.grid(axis="x")
        ax.set_xlabel("7일 뒤 가격 오차 감소율(%)")
        ax.set_title("앞으로 7일의 실제 물량을 넣으면 줄어드는 가격 오차(예측이 아닌 가정 계산)")
        save(fig, to, "05_if_supply_known")
    c = w / "head_spike_cal.csv"
    if c.exists():
        c = pd.read_csv(c)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for ax, t in zip(axes, ("D7", "D30", "NM"), strict=True):
            for side, col in (("up", ORANGE), ("dn", BLUE)):
                q = c[(c.target == t) & (c.side == side)]
                ax.plot(q.mean_prob, q.observed, "o-", color=col, label="급등" if side == "up" else "급락")
            ax.plot([0, 85], [0, 85], color=GRAY, lw=1)
            ax.set_title(SHORT[t])
            ax.set_xlabel("예측한 확률(%)")
        axes[0].set_ylabel("실제로 일어난 비율(%)")
        axes[0].legend()
        fig.suptitle("급등락 확률은 맞는가(대각선에 가까울수록 맞음)", x=0.01, ha="left", fontweight="bold")
        save(fig, to, "06_spike_calibration")


SHEETS = [("기존 품목 전체", "head_old.csv"), ("신규·품종 전체", "head_pool.csv"), ("방법별 오차", "head_pool_methods.csv"), ("기존 방법별 오차", "head_old_methods.csv"), ("개발 기간 기존", "dev_old.csv"), ("개발 기간 신규", "dev_pool.csv"), ("새 자료 기여", "head_ablation.csv"),
          ("품종 전환", "head_trans.csv"), ("전환 서비스 표본", "head_trans_service.csv"), ("가락 물량 예측", "arrive_scores.csv"), ("월보 대 실제 물량", "outlook_check.csv"), ("전국 공급 예측", "national_scores.csv"), ("물량을 안다면", "supply_value.csv"),
          ("부위별 다섯 부위 평균", "cuts9_pooled.csv"), ("미리 고른 방법과 비교", "fair9.csv"), ("경매가 앞섬", "auction_lag9.csv"),
          ("급등락 확률", "head_spike_prob.csv"), ("급등락 오차", "head_spike_error.csv"), ("확률 보정", "head_spike_cal.csv"), ("예측 범위", "head_range.csv"), ("부위별", "cuts9_scores.csv"), ("환율·수입산", "fx9.csv"), ("경제적 가치", "econ9.csv"), ("앞선 신호", "drivers.csv"),
          ("품목 특성", "item_profile.csv"), ("약한 달", "item_bad_month.csv"), ("가격 정의", "definition9.csv"), ("조사 도시", "city_choice9.csv"), ("실전 요약", "live/live_summary.csv"), ("실전 예측", "live_latest.csv")]

COLUMNS = {"key / item": "가격 줄 이름(한글 이름은 '가격 정의' 시트)", "target": "D1~D30 = n일 뒤, A7·A30 = 앞 7·30일 평균, CM = 이번 달, NM = 다음 달, M2~M12 = n달 뒤 월평균", "view": "기준일. all = 전체, first = 월초, d5~d25 = 그날, eom = 말일. 핵심은 NM + d23",
           "best / best_mape": "1~8차 후보 가운데 정답을 본 뒤 가장 낮은 방법과 그 MAPE", "cand": "9차 후보. r9 = 9차 결합, r9b = r9와 1~7차 최고의 평균", "r9_mape": "9차 MAPE(%)", "gain_pct": "상대 개선율(%). 음수는 나빠짐",
           "ci_low / ci_high": "오차 차이(9차 − 상대, %p)의 90% 구간. 둘 다 음수면 9차가 뚜렷이 나음. ci6은 6개월 묶음", "p / holm_p": "보정 전 p와 여러 칸을 감안한 p", "decision": "CONFIRMED 확인, BETTER 낫지만 불확실, TIE 같음, WORSE 나쁨",
           "n / blocks": "기준일 수 / 정답 달 수", "median_ape, top10, wape, mae, rmse": "중앙값 오차, 상위 10% 평균 오차, 금액 가중 오차, 원 단위 오차", "direction_hit": "오를지 내릴지를 맞힌 비율(%)", "cov80": "80% 범위에 실제가 든 비율(%)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--r8", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    w = a.work
    (w / "tables").mkdir(exist_ok=True)
    fp, new, va = old_page(w, a.r8, a.data_dir), new_page(w), varieties(w, a.r8)
    for n, t in (("existing", fp), ("new", new), ("varieties", va)):
        t.round(3).to_csv(w / f"tables/{n}.csv", index=False)
    charts(w, a.to / "charts", fp, new)
    guide = pd.DataFrame([("이 파일", "9차 연구의 모든 결과. 정확도는 모두 백테스트(정답 2022-01~2026-11)이고 실전 채점은 0건"), *COLUMNS.items()], columns=["열 이름", "뜻"])
    with pd.ExcelWriter(a.to / "FARMPRICE_R9_RESULTS.xlsx", engine="openpyxl") as x:
        for name, t in [("안내", guide), ("첫 페이지(기존)", fp.round(2)), ("첫 페이지(신규)", new.round(2)), ("품종·작형", va.round(3)), *[(n, pd.read_csv(w / f).round(4)) for n, f in SHEETS if (w / f).exists()]]:
            t.to_excel(x, sheet_name=name[:31], index=False)
            ws = x.sheets[name[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for i, c in enumerate(t.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 110 if (name, c) == ("안내", "뜻") else 34 if name == "안내" else min(40, max(10, len(str(c)) * 1.8))
    show = ["품목", "예측 기간", "R1~R8 최고 MAPE", "R9 MAPE", "상대 개선율(%)", "목표 MAPE", "목표 달성 여부", "근거의 신뢰 수준"]
    print(pd.concat([fp, new])[show].round(2).to_string())


if __name__ == "__main__":
    main()
