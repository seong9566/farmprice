"""11차 보고서를 결과 CSV에서 만든다. 숫자는 표에서 읽고, 글의 판단만 여기에 적는다.

    python scripts/research/r11/write11.py --out <보고서 폴더>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data11 as D

W, ROOT = D.W / "r11", HERE.parents[2]
KO = {"onion": "양파", "clove": "깐마늘", "bulb": "통마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지", "garlic": "마늘"}
TN = {"NM": "다음 달", "M3": "3개월", "M6": "6개월"}
rd = lambda n: pd.read_csv(W / f"{n}.csv")


def md(t: pd.DataFrame, digits: int = 2) -> str:
    def f(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)) or v is pd.NaT:
            return "없음"
        if isinstance(v, (bool, np.bool_)):
            return "예" if v else "아니오"
        if isinstance(v, (float, np.floating)):
            return f"{v:,.{digits}f}"
        return f"{v:,}" if isinstance(v, (int, np.integer)) and abs(v) > 999 else str(v)
    head = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * t.shape[1]
    return head + "\n" + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False)) + "\n"


def frames() -> dict:
    x = {}
    m = rd("head_models")
    m = m[m["view"] == "전체"]
    t = m[m.item.isin(["onion", "pork"])]
    x["ab"] = pd.DataFrame({"품목": t.item.map(KO), "기간": t.target.map(TN), "계절": t.base, "A: 10차": t.A, "B: 새 자료만": t.B, "C: 행동 변수": t.C, "가상시장만": t.sim, "D: 가상시장": t.D, "E: 글에서 뽑은 신호": t.E, "F: 섞음": t.F, "섞은 가짜 자료": t.B_shuf})
    t = m[~m.item.isin(["onion", "pork"])]
    x["others"] = pd.DataFrame({"품목": t.item.map(KO), "기간": t.target.map(TN), "계절": t.base, "A: 10차": t.A, "B: 새 자료만": t.B, "C: 행동 변수": t.C, "S: 대체재": t.S, "F: 섞음": t.F})
    h = rd("head_hypo")
    g = h[h.hypo == "H1"]
    p = g.pivot(index=["item", "target"], columns=["cand", "against"], values="gain_pct")
    x["h1"] = pd.DataFrame([{"품목": KO[i], "기간": TN[t], "D의 이득(10차 대비 %)": r[("D", "A")], "D의 이득(새 자료만 대비 %)": r[("D", "B")], "F의 이득(10차 대비 %)": r[("F", "A")], "F의 이득(새 자료만 대비 %)": r[("F", "B")], "둘 다 5% 넘나": bool(min(r[("D", "A")], r[("D", "B")]) >= 5 or min(r[("F", "A")], r[("F", "B")]) >= 5)} for (i, t), r in p.iterrows()])
    g = h[h.hypo == "H2"]
    x["h2"] = pd.DataFrame({"품목": g.item.map(KO), "기간": g.target.map(TN), "11차 후보": g.mape_cand, "10차": g.mape_ref, "이득(%)": g.gain_pct, "이긴 해": g.years_won, "Holm p": g.p_holm})
    g = h[h.hypo.str.startswith("H3") & h.target.str.contains("2024-01~") & (h.against == "c10")]
    p = g.assign(v=g.target.str.extract(r"다음 달 (.*?) 2024")[0]).pivot(index="item", columns="v", values=["mape_ref", "mape_cand"])
    order = ["5부위", "10부위", "삼겹살", "목심", "앞다리", "뒷다리", "등심", "안심", "갈비", "항정살", "가브리살", "갈매기살"]
    x["cuts"] = pd.DataFrame([{"부위": o, "10차 23일 9시": p.loc[o, ("mape_ref", "23일 9시")], "11차 후보 23일 9시": p.loc[o, ("mape_cand", "23일 9시")], "10차 말일": p.loc[o, ("mape_ref", "말일")], "11차 후보 말일": p.loc[o, ("mape_cand", "말일")]} for o in order])
    t = rd("targets11")
    x["targets"] = pd.DataFrame({"구분": t.kind.replace({"높을수록": "방향·급등"}), "품목": t["item"], "무엇": t.what, "10차 보고값": t.r10, "11차": t.r11, "목표": t.target, "도전": t.stretch, "달성": t.met, "덧붙임": t.note.fillna("")})
    b = rd("behav_head")
    name = {"kill": "돼지 도축", "imports": "돼지 수입", "stock_dom": "국내산 재고", "stock_imp": "수입산 재고", "use": "돼지 겉보기 소비", "belly_dom": "국내산 삼겹살 재고", "belly_imp": "수입산 삼겹살 재고", "onion_imports": "양파 수입"}
    b["best"] = b[["ly", "norm", "f_yoy", "ar"]].min(axis=1)
    x["behav"] = pd.DataFrame({"무엇": b.target.map(name), "몇 달 뒤": b.h, "작년 같은 달": b.ly, "평년": b["norm"], "통계식": b.ar, "행동식": b.beh, "행동만": b.beh_only, "섞음": b["mix"], "가장 나은 단순 방법 대비(%)": b.mix_gain_pct})
    rows = []
    for f, n in (("area_dev", "2005~2021 개발"), ("area_head", "2022~2025 채점"), ("area_all", "2005~2025 전체")):
        for r in rd(f).itertuples():
            rows.append({"기간": n, "품목": KO[r.item], "작년과 같음": r.last, "5년 평균": r.mean5, "값만": r.price, "기억식(11차)": r.memory, "기억식의 이득(%)": r.gain_memory_pct})
    x["area"] = pd.DataFrame(rows)
    a = rd("ablate_head").rename(columns={"item": "품목", "name": "뺀 것"})
    a["품목"] = a["품목"].map(KO)
    d = rd("ablate_dev")
    x["ablate"] = a.assign(**{"개발 기간 3개월 변화": d["3개월 변화"], "개발 기간 6개월 변화": d["6개월 변화"]})
    s = rd("agents_storage")
    x["storage"] = pd.DataFrame({"방식": s.agent, "평균 오차(%p)": s.mae_pp, "가장 큰 오차(%p)": s.worst_pp})
    t = rd("agents_tab")
    t = t[t.period == "2022~2026"].groupby(["behavior", "agent"]).agg(mape=("mape", "mean")).reset_index().pivot(index="agent", columns="behavior", values="mape").rename(columns=name).reset_index().rename(columns={"agent": "방식"})
    x["tab"] = t
    t = rd("match11")
    x["match"] = pd.DataFrame({"품목": t["item"].map(KO), "무엇": t.what, "몇 달 뒤": t.k, "건수": t.n, "가상시장 오차(%)": t.mape_sim, "지금 값 유지(%)": t.mape_keep, "평년(%)": t.mape_season, "치우침(%)": t.bias_pct, "평년과의 차이 상관": t.corr_anomaly, "80% 범위에 든 비율": t.in80_pct})
    t = rd("scale11")
    x["scale"] = pd.DataFrame({"품목": t["item"].map(KO), "업체 수": t.agents, "반복 수": t.paths, "한 번 도는 시간(초)": t.seconds, "난수를 바꿀 때 흔들림(%)": t.seed_sd_pct, "가장 큰 메모리(MB)": t.peak_rss_mb})
    t = rd("spike_head")
    x["spike"] = pd.DataFrame({"품목": t["item"].map(KO), "기간": t.target.map({"d30": "30일", "m1": "다음 달"}), "방향": t.side.map({"up": "급등", "dn": "급락"}), "사건이 있던 달": t.event_months, "10차 AUC": t.auc10, "행동 더함 AUC": t.auc11, "10차 정밀도": t.precision10, "10차 재현율": t.recall10, "행동 더함 정밀도": t.precision11, "행동 더함 재현율": t.recall11})
    t = rd("sub11")
    en = {**KO, "daepa": "대파", "jjokpa": "쪽파", "radish": "무", "baechu": "배추", "yangbaechu": "양배추", "citrus": "감귤", "sweetpotato": "고구마", "potato": "감자", "aehobak": "애호박", "cucumber_dadagi": "다다기오이", "pepper_green": "풋고추", "cherry": "방울토마토", "tomato": "토마토", "spinach": "시금치", "lettuce_red": "적상추", "rice": "쌀"}
    t["other"], t["item"], t["verdict"] = t["other"].map(en), t["item"].map(en), t.verdict.replace("대체 신호 있음", "함께 움직임")
    x["sub"] = pd.DataFrame({"값이 움직인 품목": t["other"], "따라 움직이나 본 품목": t["item"], "주 수": t.weeks, "4주 뒤(1%당 %)": t.after_4w, "8주 뒤": t.after_8w, "p": t.p_4w, "판정": t.verdict})
    t = rd("fx11")
    k = t[t.months_after.isin([0, 1, 2, 3, 6, 12])].pivot_table(index=["item", "step"], columns="months_after", values="change_for_fx_up10_pct").reset_index()
    k["item"] = k["item"].map(KO)
    x["fx"] = k.rename(columns={"item": "품목", "step": "단계", **{c: f"{c}달 뒤(%)" for c in (0, 1, 2, 3, 6, 12)}})
    t = rd("scenario11")
    x["scen"] = pd.DataFrame({"품목": t["item"], "시나리오": t.scenario, "첫 달(%)": t.month1_change_pct, "가장 큰 변화(%)": t.peak_change_pct, "금액(원/kg)": t.peak_change_won, "그 달": t.peak_month, "영향 시작(달)": t.onset_months, "1% 넘는 달 수": t.months_over_1pct, "회복(달)": t.recovery_months, "최고가": t.max_price, "최저가": t.min_price, "여섯 달 소비(%)": t.supply_use_6m_pct, "석 달 뒤 재고(%)": t.stock_change_3m_pct, "여섯 달 수입(%)": t.imports_6m_pct, "첫 석 달 출하(%)": t.shipper_first3_pct})
    z = x["scen"]
    small = z["가장 큰 변화(%)"].abs() < 1
    z["영향 시작(달)"] = np.where(z["영향 시작(달)"].isna(), "1% 미만", z["영향 시작(달)"].map("{:.0f}".format))
    z["회복(달)"] = np.where(small, "1% 미만", np.where(z["회복(달)"].isna(), "18달 안에 안 돌아옴", z["회복(달)"].map("{:.0f}".format)))
    x["scen"] = z[z["시나리오"] != "기준선"]
    x["scen_basis"] = pd.DataFrame({"품목": t["item"], "시나리오": t.scenario, "충격 크기의 근거": t.basis})
    t = rd("econ11")
    t = t[t["item"].isin(["다섯 부위 평균", "돼지(경락가)", "양파"])]
    x["econ"] = pd.DataFrame({"누가": t.user, "무엇": t["item"], "비용": t.cost_level + t.cost_pct.map(lambda v: f"({v:.1f}%)"), "방법": t.policy, "달 수": t.months, "덜 낸 비율(%)": t.save_pct, "가장 나빴던 달(%)": t.worst_month_pct, "가장 나은 단순 방법 대비(%p)": t.extra_pp, "90% 구간 아래": t.ci_low, "위": t.ci_high})
    t = rd("econ11_farm")
    x["farm"] = pd.DataFrame({"비용": t.cost_level, "기간": t.period, "방법": t.policy, "연산 수": t.crops, "남는 값(원/kg)": t.won_per_kg, "평년 달력대로 대비(%)": t.vs_calendar_pct, "예측 없는 방법 가운데 가장 나은 것 대비(%)": t.vs_best_plain_pct, "가장 나빴던 연산(%)": t.worst_crop_pct})
    x["when"] = rd("econ11_when").rename(columns={"part": "부위", "wait": "기다린 기간", "mean_abs_change_pct": "평균 변화 크기(%)", "up_over_4pct_share": "4% 넘게 오른 비율(%)"})
    t = rd("hypo11")
    x["hypo"] = pd.DataFrame({"물음": t.question, "시험": t.test, "대상": t["item"].replace(KO), "건수": t.n, "결과": t.effect, "단위": t.unit, "p": t.p, "덧붙임": t.note})
    t = rd("live_scored")
    x["live"] = t.groupby(["round", "target", "status", "model"]).agg(건수=("ape", "size"), 평균오차=("ape", "mean")).reset_index().rename(columns={"round": "차수", "target": "기간", "status": "상태", "model": "모델", "평균오차": "평균 오차(%)"})
    x["waiting"] = rd("live_waiting").rename(columns={"round": "차수", "why": "못 채점한 까닭", "n": "건수", "first_scoreable": "가장 이른 채점일"})
    a = pd.read_parquet(W / "ann_head_pred.parquet")
    e = lambda c: np.abs(np.expm1(a[c] - a.actual)) * 100
    t = pd.DataFrame({"item": a["item"], "late": a.year >= 2022, "운영": e("oper"), "평년": e("normal"), "작년 같은 달": e("last_year"), "가상시장": e("sim"), "절반씩": e("half")})
    v = t.groupby("item")[["운영", "평년", "작년 같은 달", "가상시장", "절반씩"]].mean()
    u = t[t.late].groupby("item")[["운영", "가상시장", "절반씩"]].mean().add_suffix("(2022~)")
    x["annual"] = v.join(u).reset_index().assign(item=lambda q: q["item"].map(KO)).rename(columns={"item": "품목"})
    r10 = (ROOT / "docs/research/round10/FARMPRICE_R10_COMPREHENSIVE_REPORT.md").read_text(encoding="utf8")
    k = r10.split("### 다음 달 월평균 가격의 변천")[1].split("\n\n")[1].splitlines()
    x["rounds"] = "\n".join([k[0] + " 11차 |", k[1] + "---|", *[r + " 10차와 같음 |" for r in k[2:]]]) + "\n"
    import json

    L = [json.loads(z) for z in open("/mnt/project-files/data/processed/research-r10/home/ledger/forecasts.jsonl", encoding="utf8")]
    rows = []
    for r in L:
        if r["series"] in KO and r["target_name"] in ("d7", "d30", "m1", "m3", "m6") and not r.get("replay"):
            iv = (r.get("interval") or {}).get("80")
            rows.append({"품목": KO[r["series"]], "기간": {"d7": "7일 뒤", "d30": "30일 뒤", "m1": "2027년 1월 평균", "m3": "2027년 3월 평균", "m6": "2027년 6월 평균"}[r["target_name"]], "지금 값": round(r["current_price"]), "예측": round(r["prices"].get("serve", r["prices"].get("final10"))), "80% 범위": f"{iv[0]:,.0f}~{iv[1]:,.0f}" if iv else "없음"})
    x["latest"] = pd.DataFrame(rows)
    return x


def charts(x: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999", "font.size": 10})
    c = ["#257de0", "#f47230", "#00b894", "#999999"]
    out.mkdir(parents=True, exist_ok=True)
    t = x["ab"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (i, g) in zip(ax, t.groupby("품목", sort=False)):
        for j, k in enumerate(["A: 10차", "가상시장만", "D: 가상시장"]):
            b = a.bar(np.arange(3) + (j - 1) * 0.27, g[k], 0.25, color=[c[3], c[1], c[0]][j], label={"A: 10차": "10차", "가상시장만": "가상시장만", "D: 가상시장": "10차에 가상시장을 더함"}[k])
            a.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
        a.set_xticks(range(3), g["기간"])
        a.set_title(i, loc="left")
    ax[0].legend(frameon=False, fontsize=9)
    fig.suptitle("평균 오차율(%, 2022~2026년 과거 시험)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "01_price_models.png", dpi=160)
    t = rd("behav_head")
    t["best"] = t[["ly", "norm", "f_yoy", "ar"]].min(axis=1)
    t = t[t.h.eq(3) & t.target.isin(["kill", "imports", "use", "stock_imp", "stock_dom"])]
    fig, a = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(t))
    for j, (k, n) in enumerate((("best", "가장 나은 단순 방법"), ("mix", "행동을 더한 식"))):
        a.bar_label(a.barh(y + (j - 0.5) * 0.36, t[k], 0.34, color=[c[3], c[0]][j], label=n), fmt="%.1f", fontsize=8, padding=2)
    a.set_yticks(y, t.target.map({"kill": "도축", "imports": "수입", "use": "소비", "stock_imp": "수입산 재고", "stock_dom": "국내산 재고"}))
    a.invert_yaxis()
    a.legend(frameon=False, fontsize=9)
    a.set_title("석 달 뒤 행동 예측의 오차율(%)", loc="left")
    fig.tight_layout()
    fig.savefig(out / "02_behaviour.png", dpi=160)
    t = rd("scenario11")
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
    for a, (i, g) in zip(ax, t[t.scenario != "기준선"].groupby("item", sort=False)):
        g = g.sort_values("peak_change_pct")
        a.barh(g.scenario, g.max_up_pct, color=c[1], height=0.6, label="가장 많이 오른 때")
        a.barh(g.scenario, g.max_down_pct, color=c[0], height=0.6, label="가장 많이 내린 때")
        a.axvline(0, color="#999", lw=0.8)
        a.set_title(f"{i}: 충격이 없을 때와의 차이(%)", loc="left")
        a.tick_params(axis="y", labelsize=8)
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "03_scenarios.png", dpi=160)
    t = rd("hypo11")
    t = t[t.question.str.contains("비대칭") & t["item"].isin(["삼겹살", "목심", "앞다리", "뒷다리", "등심", "10부위"]) & t.test.str.contains("4주")]
    z = t.note.str.extract(r"오를 때 (-?\d+)%, 내릴 때 (-?\d+)%").astype(float)
    fig, a = plt.subplots(figsize=(8, 3.6))
    for j, n in enumerate(("경락가가 오를 때", "경락가가 내릴 때")):
        a.bar_label(a.bar(np.arange(len(z)) + (j - 0.5) * 0.38, z[j], 0.36, color=[c[1], c[0]][j], label=n), fmt="%.0f", fontsize=8, padding=2)
    a.set_xticks(range(len(z)), t["item"])
    a.legend(frameon=False, fontsize=9)
    a.set_title("4주 동안 부위 도매가에 옮겨진 몫(%)", loc="left")
    fig.tight_layout()
    fig.savefig(out / "04_asymmetry.png", dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    x = frames()
    charts(x, a.out / "charts")
    for src in sorted((HERE / "reports").glob("*.md")):
        s = src.read_text(encoding="utf8")

        def put(m):
            k, _, rest = m[1].partition("|")
            v = x[k]
            if isinstance(v, str):
                return v
            for q in [r for r in rest.split("|") if r]:
                c, _, w = q.partition("=")
                v = v[v[c].astype(str).isin(w.split(","))] if w else v[c.split(",")]
            return md(v)
        s = re.sub(r"\{\{(.+?)\}\}", put, s)
        assert "{{" not in s
        (a.out / src.name).write_text(s, encoding="utf8")
        print(src.name, len(s))
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    sheets = {"목표": "targets", "모델 A~F": "ab", "다른 품목": "others", "H1 판정": "h1", "H2 판정": "h2", "부위별": "cuts", "연간": "annual", "행동 예측": "behav", "면적 결정": "area", "하나씩 빼 보기": "ablate", "행동표 방식 비교": "tab", "저장 출고 방식 비교": "storage", "행동경제 가설": "hypo", "가상과 실제": "match", "규모와 시간": "scale", "급등락": "spike", "대체 관계": "sub", "환율": "fx", "시나리오": "scen", "시나리오 근거": "scen_basis", "구매 가상 손익": "econ", "농가 가상 손익": "farm", "기다릴 때 변화": "when", "실전 채점": "live", "채점 대기": "waiting", "최신 예측": "latest"}
    with pd.ExcelWriter(a.out / "FARMPRICE_R11_RESULTS.xlsx", engine="openpyxl") as w:
        pd.DataFrame({"표": list(sheets), "읽는 법": ["오차율은 낮을수록 좋다. 2022-01~2026-11 과거 시험이며 온전한 미래의 실전 성적이 아니다" if n in ("목표", "모델 A~F", "다른 품목", "부위별") else "가상 계산이며 실거래가 아니다" if "손익" in n or n.startswith("시나리오") else "" for n in sheets]}).to_excel(w, sheet_name="안내", index=False)
        for n, k in sheets.items():
            x[k].to_excel(w, sheet_name=n, index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font, c.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
            for i, col in enumerate(ws.columns, 1):
                ws.column_dimensions[get_column_letter(i)].width = min(60, max(9, max(sum(2 if ord(ch) > 255 else 1 for ch in str(c.value if not isinstance(c.value, float) else round(c.value, 2))) for c in col) + 2))
                for c in col[1:]:
                    if isinstance(c.value, float):
                        c.number_format = "#,##0.00"
    print("xlsx", len(sheets) + 1)


if __name__ == "__main__":
    main()
