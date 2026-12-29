"""10차 보고서의 표, 그림, 엑셀. 결과 파일만 읽는다(다시 채점하지 않는다).

    python scripts/research/r10/report10.py --w <작업 폴더> --to docs/research/round10

R10 MAPE = 개발 기간 성적으로 고정한 final10. R1~R9 최고 = 정답을 본 뒤 가장 낮은 값(사후).
신뢰 수준: 확인(90% 구간과 Holm p 모두 통과) / 구간만 통과 / 약함(1% 넘게 낮지만 불확실) / 비김 / 없음(나쁨).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8")]
from report8 import AQUA, BLUE, GRAY, INK, METHOD, ORANGE, SOFT, save
from report9 import COLS, GOAL, NEWGOAL, OLD
from series8 import ITEM32

GOAL = GOAL | {"beef": (1.5, 2.5, 2.3, 4, 6, 5.5)}
NEWGOAL = NEWGOAL | {"파프리카": (8, 13, 12), "애호박": (10, 17, 13), "풋고추": (11, 17, 13)}
NAMES = METHOD | {"prior": "1~7차 최고 결합", "g8": "8차 전역 모델", "g8b": "8차 평균", "base": "운영 예측", "ops": "운영 예측", "g8s": "8차 급등락 반영", "lgbm": "8차 나무 모델", "ridge": "8차 릿지", "r9": "9차 결합", "r9b": "9차와 기존의 평균", "now": "현재 가격 유지",
                  "c10": "10차 결합(c10)", "g10": "10차 축산 결합(g10)", "p10": "10차 장기 결합(p10)", "o10": "10차와 운영의 평균(o10)", "last": "운영 + 최근 변화(last)", "season_half": "계절 절반"}
T = {"D7": "d7", "D30": "d30", "NM": "m1", "M3": "m3", "M6": "m6"}
TRUST = {"확인": "확인(백테스트)", "구간만 통과": "구간만 통과(백테스트)", "나음(불확실)": "약함", "비김": "비김", "나쁨": "없음"}
LIVE = 0  # 온전히 미래였던 예측 가운데 채점된 것
name = lambda x: NAMES.get(x, x)


def goal_text(r10: float, best: float, goal: float) -> str:
    return "달성" if r10 <= goal else "기존 방법만 달성" if best <= goal else "미달"


def line(ko: str, label: str, oper: float, r, goal: float, served: str, trust: str, note: str = "") -> dict:
    a, b = r.best9_mape, r.final_mape
    return {"품목": ko, "예측 기간": label, "기존 운영 MAPE": oper, "R1~R9 최고 MAPE": a, "R10 MAPE": b, "절대 개선폭(%p)": a - b, "상대 개선율(%)": (1 - b / a) * 100, "운영 대비 개선율(%)": (1 - b / oper) * 100 if np.isfinite(oper) else np.nan, "목표 MAPE": goal, "목표 달성 여부": goal_text(b, a, goal),
            "실전 채점 건수": LIVE, "신뢰 수준": trust, "최종 권장 모델": name(served), "R1~R9 최고 방법": name(r.best9), "90% 구간(R10−최고)": f"{r.ci_low:+.2f}~{r.ci_high:+.2f}", "n": r.n, "정답 달 수": r.blocks, "비고": note}


def existing(w: Path) -> pd.DataFrame:
    o, p = pd.read_csv(w / "r10/head10_old.csv"), pd.read_csv(w / "r10/head10_pool.csv")
    h = pd.read_csv(w / "r10/hypo10.csv")
    h = h[h.hypothesis.str.startswith("H1")].set_index(["series", "target"]).verdict
    sv = pd.read_csv(w / "r10/serve_mape.csv").set_index(["key", "target_name"]).serve
    ann = pd.read_csv(w / "r8/ann_scores.csv")
    ann = ann[ann.period == "2017-2026"].set_index("key").oper
    month = {"NM": 4.28, "M3": 5.90, "M6": 7.25}  # 통마늘 운영 월 줄(9차 보고서와 같음)
    rows = []
    for ko, item in OLD.items():
        for i, (t, view, label) in enumerate(COLS):
            goal = GOAL[item][i]
            if t == "ANN":
                rows.append({"품목": ko, "예측 기간": label, "기존 운영 MAPE": ann[item], "R1~R9 최고 MAPE": ann[item], "목표 MAPE": goal, "목표 달성 여부": "미달", "실전 채점 건수": LIVE, "신뢰 수준": "없음", "최종 권장 모델": "운영 예측", "비고": "연간은 10차 후보를 내지 않음(8·9차에서 결합이 운영 예측을 이기지 못함)"})
                continue
            if item == "bulb":
                r = p[(p.key == "bulb_daeseo") & (p.target == t) & (p["view"] == view)].iloc[0]
                if t in month:
                    rows.append({"품목": ko, "예측 기간": label, "기존 운영 MAPE": month[t], "R1~R9 최고 MAPE": month[t], "목표 MAPE": goal, "목표 달성 여부": "미달", "실전 채점 건수": LIVE, "신뢰 수준": "없음", "최종 권장 모델": "운영 예측",
                                 "비고": f"운영은 월 1회 줄. 일별 난지(대서) 줄로는 R10 {r.final_mape:.2f}, {name(r.best9)} {r.best9_mape:.2f}"})
                else:
                    rows.append(line(ko, label, np.nan, r, goal, sv.get(("bulb_daeseo", T[t]), r.final), TRUST[h["bulb_daeseo", t]], "난지(대서) 일별 줄, 2020-06부터"))
                continue
            r = o[(o["item"] == item) & (o.target == t) & (o["view"] == view)].iloc[0]
            rows.append(line(ko, label, r.oper_mape, r, goal, sv.get((item, T[t]), r.final), TRUST[h[item, t]]))
    return pd.DataFrame(rows)


def new_items(w: Path) -> pd.DataFrame:
    p, h = pd.read_csv(w / "r10/head10_pool.csv"), pd.read_csv(w / "r10/hypo10.csv")
    h = h[h.hypothesis.str.startswith("H2")].set_index(["series", "target"]).verdict
    sv = pd.read_csv(w / "r10/serve_mape.csv").set_index(["key", "target_name"]).serve
    rows = []
    for ko, key in ITEM32.items():
        if ko in OLD:
            continue
        for i, (t, view, label) in enumerate(COLS[:5]):
            q = p[(p.key == key) & (p.target == t) & (p["view"] == view)]
            if q.empty:
                rows.append({"품목": ko, "예측 기간": label, "실전 채점 건수": LIVE, "목표 달성 여부": "판단 불가", "신뢰 수준": "자료 부족", "비고": "그 때의 정답이 여덟 달보다 적거나 가격 조사가 없음"})
                continue
            r = q.iloc[0]
            given = ko in NEWGOAL and i < 3
            rows.append({**line(ko, label, np.nan, r, NEWGOAL[ko][i] if given else r.best9_mape * 0.9, sv.get((key, T[t]), r.final), TRUST.get(h.get((key, t)), "")), "목표의 뜻": "지시문 숫자" if given else "R1~R9 최고보다 10% 감소", "단순 방법 최고 MAPE": r.simple_mape, "현재 가격 유지 MAPE": r.now_mape})
    return pd.DataFrame(rows)


def varieties(w: Path) -> pd.DataFrame:
    p, meta = pd.read_csv(w / "r10/head10_pool.csv"), pd.read_csv(w / "base/series_meta.csv").set_index("key").ko
    p = p[~p.key.isin(set(ITEM32.values()))]
    p = p[((p["view"] == "all") & p.target.isin(["D7", "D30", "M3", "M6"])) | ((p["view"] == "d23") & (p.target == "NM"))]
    return pd.DataFrame({"품종·작형": p.key.map(meta), "예측 기간": p.target.map({c[0]: c[2] for c in COLS}), "현재 가격 유지": p.now_mape, "R1~R9 최고 MAPE": p.best9_mape, "R10 MAPE": p.final_mape, "상대 개선율(%)": p.gain_pct, "90% 구간": [f"{a:+.2f}~{b:+.2f}" for a, b in zip(p.ci_low, p.ci_high)], "정답 달 수": p.blocks, "key": p.key})


def best_model(w: Path) -> pd.DataFrame:
    sv, p = pd.read_csv(w / "r10/serve_mape.csv"), pd.read_csv(w / "base/series_meta.csv").set_index("key").ko
    ko = p.to_dict() | {v: k for k, v in ITEM32.items()}
    sv = sv[sv.key.isin(ITEM32.values())].assign(ko=lambda d: d.key.map(ko), v=lambda d: d.serve.map(name) + " " + d.serve_mape.map("{:.2f}".format))
    t = sv.pivot_table(index="ko", columns="target_name", values="v", aggfunc="first")[["d1", "d3", "d7", "d14", "d30", "a7", "a30", "m0", "m1", "m2", "m3", "m6", "m12"]]
    return t.reindex([k for k in ITEM32 if k in t.index]).reset_index()


def charts(w: Path, to: Path, fp: pd.DataFrame) -> None:
    to.mkdir(parents=True, exist_ok=True)
    r = lambda n: pd.read_csv(w / f"r10/{n}.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.8))
    for ax, ko in zip(axes.flat, [k for k in OLD if k != "통마늘"], strict=True):
        g = fp[(fp["품목"] == ko) & fp["R10 MAPE"].notna()]
        x = np.arange(len(g))
        ax.bar(x - 0.27, g["기존 운영 MAPE"], 0.26, color=GRAY, label="지금 운영")
        ax.bar(x, g["R1~R9 최고 MAPE"], 0.26, color=AQUA, label="1~9차 최고(사후)")
        b = ax.bar(x + 0.27, g["R10 MAPE"], 0.26, color=BLUE, label="10차(실전과 같은 모델)")
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=SOFT, padding=2)
        ax.hlines(g["목표 MAPE"], x - 0.42, x + 0.42, color=INK, lw=2, label="목표")
        ax.set_xticks(x, [s.split("(")[0].replace(" 뒤", "") for s in g["예측 기간"]], fontsize=8)
        ax.set_title(ko)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("기존 품목의 예측 오차(MAPE %, 정답 2022-01~2026-11 과거 시험)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "01_existing_items")

    c = r("cutcmp10")
    c = c[~c.part.str.contains("평균")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, v in zip(axes, ("23일", "말일"), strict=True):
        g = c[c["view"] == v].sort_values("c10")
        x = np.arange(len(g))
        ax.bar(x - 0.27, g["last"], 0.26, color=GRAY, label="지난달 값 그대로")
        ax.bar(x, g.avg9, 0.26, color=AQUA, label="9차 식(공개일 준수)")
        b = ax.bar(x + 0.27, g.c10, 0.26, color=BLUE, label="10차")
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=SOFT, padding=2)
        ax.set_xticks(x, g.part, fontsize=8)
        ax.set_title(f"{v}에 낸 예측")
    axes[0].set_ylabel("MAPE %")
    axes[0].legend(fontsize=8)
    fig.suptitle("돼지 부위별 다음 달 평균 도매가의 오차", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "02_pork_cuts")

    v = r("range_vs9")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, ti, color in ((axes[0], "cover9", "9차", GRAY), (axes[1], "cover10", "10차", BLUE)):
        ax.hist(v[col].clip(40, 100), bins=np.arange(40, 102, 2.5), color=color)
        ax.axvspan(75, 85, color=AQUA, alpha=0.25, lw=0)
        ax.set_title(f"{ti}: 목표 75~85% 안 {v[col].between(75, 85).mean() * 100:.0f}%")
        ax.set_xlabel("80% 범위에 실제가 든 비율(%)")
    axes[0].set_ylabel("품목 × 기간 칸 수")
    fig.suptitle("80% 범위의 포함률(637칸, 같은 예측 줄)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "03_range_coverage")

    d = r("head10_direction_cal")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (t, ti) in zip(axes, {"D7": "7일 뒤", "D30": "30일 뒤", "NM": "다음 달"}.items(), strict=True):
        for side, color, lab in (("up", ORANGE, "3% 넘게 오름"), ("dn", BLUE, "3% 넘게 내림")):
            q = d[(d.target == t) & (d.side == side)]
            ax.plot(q.mean_prob, q.observed, "o-", color=color, label=lab)
        ax.plot([0, 100], [0, 100], color=GRAY, lw=1)
        ax.set_title(ti)
        ax.set_xlabel("예측한 확률(%)")
    axes[0].set_ylabel("실제 비율(%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("방향 확률은 맞는가(대각선에 가까울수록 맞음)", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "04_direction_calibration")

    s = r("head10_stale")
    s = s[s.horizon == "D30"].groupby("gap_days")[["interp10", "cap9", "now"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for col, color, lab in (("now", GRAY, "현재 가격 유지"), ("cap9", ORANGE, "9차 방식(30일 값으로 대신)"), ("interp10", BLUE, "10차(발행일에서 30일 뒤)")):
        ax.plot(s.index, s[col], "o-", color=color, label=lab)
    ax.set_xlabel("자료가 묵은 날수")
    ax.set_ylabel("30일 뒤 예측 MAPE %")
    ax.set_ylim(0)
    ax.legend(fontsize=8)
    ax.set_title("자료가 묵을수록 오차가 얼마나 커지나")
    save(fig, to, "05_stale_data")

    g = r("cut_pass10")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, side in zip(axes, ("오를 때", "내릴 때"), strict=True):
        for part, color in (("삼겹살", BLUE), ("목심", ORANGE), ("앞다리", AQUA), ("뒷다리", GRAY)):
            q = g[(g.part == part) & (g.side == side)].iloc[0]
            ax.plot([0, 1, 2, 4, 8], [q[f"after_{k}w"] * 100 for k in (0, 1, 2, 4, 8)], "o-", color=color, label=part)
        ax.set_title(f"경락가가 {side}")
        ax.set_xlabel("몇 주 뒤")
    axes[0].set_ylabel("경락가 변화 가운데 반영된 몫(%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("경락가 변화가 부위 도매가에 반영되는 속도", x=0.01, ha="left", fontweight="bold")
    save(fig, to, "06_pass_through")

    k = r("supply_steps")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    b = ax.bar(range(len(k)), k.price_same_week, color=[ORANGE if x > 0 else BLUE for x in k.price_same_week])
    ax.bar_label(b, fmt="%+.1f", fontsize=8, color=SOFT, padding=2)
    ax.set_xticks(range(len(k)), k.b, fontsize=8)
    ax.set_ylabel("같은 주 가격 변화(가운데 값, %)")
    ax.set_xlabel("여섯 도매시장 물량의 한 주 변화(전년 같은 주 대비)")
    ax.set_title("물량이 줄 때와 늘 때 경매 단가의 변화")
    save(fig, to, "07_volume_and_price")

    e = r("econ10")
    e = e[(e.cost_level == "보통") & e.user.isin(["음식점", "정육점"])].sort_values("extra_pp")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(range(len(e)), e.extra_pp, color=[BLUE if lo > 0 else GRAY for lo in e.ci_low])
    ax.hlines(range(len(e)), e.ci_low, e.ci_high, color=INK, lw=1)
    ax.set_yticks(range(len(e)), e.user + " " + e.ko, fontsize=8)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("예측 없는 가장 나은 규칙보다 더 아낀 비율(%p, 선은 90% 구간)")
    ax.set_title("한 주 치를 살지 두 주 치를 살지(가상 모의)")
    save(fig, to, "08_buying_value")


SHEETS = [("가설 판정", "hypo10"), ("가설 요약", "hypo10_sum"), ("기존 품목 전체", "head10_old"), ("기존 방법별 오차", "head10_old_methods"), ("신규·품종 전체", "head10_pool"), ("신규 방법별 오차", "head10_pool_methods"), ("이용자가 받는 모델", "serve_mape"), ("개발 기간 기존", "dev10_old"), ("개발 기간 신규", "dev10_pool"),
          ("부위 다음 달", "cutcmp10"), ("돼지 부위 전체 기간", "cut10_2026-11_scores"), ("한우 부위", "cut10_beef1+_2026-11_scores"), ("부위 반영 속도", "cut_pass10"), ("부위 앞뒤 관계", "cut_lead10"),
          ("범위", "head10_range"), ("범위 9차와 비교", "range_vs9"), ("방향 확률", "head10_direction"), ("방향 확률 보정", "head10_direction_cal"), ("급등락 확률", "head10_spike"), ("급등락 구간 오차", "spike_error10"), ("급등락 뒤 가격", "head10_spike_life"), ("큰 오차 예고", "head10_bigerr"),
          ("묵은 자료", "head10_stale"), ("시장 몫", "market_share"), ("시장 앞뒤 관계", "market_lead"), ("전국 물량 예측", "market_fc"), ("물량의 가격 기여", "market_value"), ("산지", "market_origin"), ("물량과 가격", "supply_price"), ("물량 변화 단계", "supply_steps"), ("수요 예측", "demand_fc"), ("수요의 가격 기여", "demand_value"),
          ("경제적 가치", "econ10"), ("급등 경보의 값", "econ10_alarm"), ("과거 시험과 실전 비교", "parity10")]
GUIDE = [("이 파일", "10차 연구의 결과. 정확도는 모두 과거 시험(정답 2022-01~2026-11)이고 실전 채점(온전히 미래였던 것)은 0건"), ("R10 MAPE / final_mape", "개발 기간(2017~2021)으로 고정한 10차 모델의 MAPE(%)"), ("R1~R9 최고 / best9_mape", "1~9차 후보 가운데 정답을 본 뒤 가장 낮은 방법의 MAPE. 1~7차 최고 결합은 날마다 다시 만들 수 없음"), ("oper_mape / 기존 운영", "지금 화면에 쓰는 운영 예측"),
         ("target", "D1~D30 = n일 뒤, A7·A30 = 앞 7·30일 평균, CM = 이번 달, NM = 다음 달, M2~M12 = n달 뒤 월평균. 부위 표의 w7~w30은 n일 뒤가 든 주"), ("view", "기준일. all = 전체, d23 = 매달 23일, eom·말일 = 말일"), ("ci_low / ci_high", "오차 차이(10차 − 상대, %p)의 90% 구간. 둘 다 음수면 10차가 뚜렷이 나음"), ("p / holm_p", "보정 전 p와 여러 칸을 감안한 p"), ("decision / verdict", "CONFIRMED = 90% 구간 통과, BETTER = 낫지만 불확실, TIE = 비김, WORSE = 나쁨. verdict의 '확인'은 Holm p < 0.05까지 통과한 것만"),
         ("돼지·한우 부위", "부분육 도매가의 원값은 이용 조건 때문에 싣지 않고 오차율과 비율만 실음"), ("부위 다음 달: avg9_knows_month", "그 달의 평균을 이미 안다고 가정한 9차 식. 실제로는 다음 달 10일쯤에야 공개되어 쓸 수 없음")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    a = ap.parse_args()
    w, tab = a.w, a.w / "r10/tables"
    tab.mkdir(exist_ok=True)
    fp, new, va, bm = existing(w), new_items(w), varieties(w), best_model(w)
    for n, t in (("existing", fp), ("new", new), ("varieties", va), ("best_model", bm)):
        t.round(3).to_csv(tab / f"{n}.csv", index=False)
    charts(w, a.to / "charts", fp)
    guide = pd.DataFrame(GUIDE, columns=["열 이름", "뜻"])
    live = [(n, pd.read_csv(f)) for n, f in (("실전 채점 요약", w / "r10/final/reports/live_summary.csv"), ("실전 대기 까닭", w / "r10/final/reports/live_waiting.csv")) if f.exists()]
    now = w / "r10/final/service/latest.csv"
    if now.exists():
        t = pd.read_csv(now)
        live.append(("최신 예측", t[t.kind == "price"]))
    with pd.ExcelWriter(a.to / "FARMPRICE_R10_RESULTS.xlsx", engine="openpyxl") as x:
        for nm, t in [("안내", guide), ("첫 페이지(기존)", fp.round(3)), ("첫 페이지(신규)", new.round(3)), ("품종·작형", va.round(3)), ("품목·기간별 모델", bm), *[(n, pd.read_csv(w / f"r10/{f}.csv").round(4)) for n, f in SHEETS], *live]:
            t.to_excel(x, sheet_name=nm[:31], index=False)
            ws = x.sheets[nm[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for i, c in enumerate(t.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 110 if (nm, c) == ("안내", "뜻") else 36 if nm == "안내" else min(40, max(10, len(str(c)) * 1.8))
    print(fp.iloc[:, :12].round(2).to_string())
    print(new.iloc[:, :12].round(2).to_string())


if __name__ == "__main__":
    main()
