"""8차 통합 보고서: 본문(report_template.md, support_template.md)에 결과 파일의 표를 채운다.

    python scripts/research/r8/write8.py --out out/r8      # docs/research/round8/FARMPRICE_R8_COMPREHENSIVE_REPORT.md
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

DOCS = Path(__file__).parents[3] / "docs/research/round8"
SHORT = {"D7": "7일", "D30": "30일", "NM": "다음 달", "M3": "3개월", "M6": "6개월"}
JUDGE = {"MET": "달성", "IMPROVED": "개선(폭 미달)", "BETTER_NOT_SIG": "불확실", "TIE": "같음", "WORSE": "나쁨"}
VIEWS = (("first", "월초"), ("d10", "10일"), ("d15", "15일"), ("d20", "20일"), ("d23", "**23일**"), ("d25", "25일"), ("eom", "말일"), ("all", "전체"))
KO = {"onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지"}


def num(x, d: int = 2) -> str:
    return "—" if pd.isna(x) else f"{x:,.{d}f}"


def md(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def tables(o: Path, r7: Path) -> dict[str, str]:
    fp, it = pd.read_csv(o / "tables/first_page.csv"), pd.read_csv(o / "tables/items32.csv")
    out = {}
    judge = JUDGE | {"BETTER_NOT_SIG": "낫지만 불확실"}
    rows = [[r["품목"], r["예측 기간"].split("(12월")[0], num(r["기존 최고 MAPE"]), num(r["R8 MAPE"]), num(r["상대 개선율(%)"], 1), num(r["목표 MAPE"], 1), r["목표 달성 여부"], "대기(0건)", r["최종 권장 알고리즘"], judge.get(r["판정"], r["판정"])] for _, r in fp.iterrows()]
    out["FIRST"] = md(["품목", "예측 기간", "기존 최고 MAPE", "R8 MAPE", "상대 개선율(%)", "목표 MAPE", "목표 달성", "실전 검증", "최종 권장 알고리즘", "8차 판정"], rows) + (
        "\n\n**신규 품목(상대 목표: 7일 −10%, 30일·다음 달 −15%)**\n\n")
    new = it[it["구분"] == "신규"]
    rows = []
    for _, r in new.iterrows():
        for t, goal in (("D7", 10), ("D30", 15), ("NM", 15)):
            if pd.isna(r[f"{t}_g8"]):
                continue
            win = r[f"{t}_판정"] in ("MET", "IMPROVED")
            rows.append([r["품목"], SHORT[t], f"{num(r[f'{t}_단순'])} ({r[f'{t}_기준']})", num(r[f"{t}_g8"]), num(r[f"{t}_개선(%)"], 1), num(r[f"{t}_단순"] * (1 - goal / 100)), "달성" if r[f"{t}_판정"] == "MET" else "미달", "대기(0건)", "전역 모델(g8)" if win else r[f"{t}_기준"], JUDGE[r[f"{t}_판정"]]])
    out["FIRST"] += md(["품목", "예측 기간", "가장 센 단순 기준 MAPE", "R8 MAPE", "상대 개선율(%)", "목표 MAPE", "목표 달성", "실전 검증", "최종 권장 알고리즘", "8차 판정"], rows) + "\n\n가지는 자료가 부족해 표에 없습니다. 신규 품목은 이전 차수의 성적이 없어 단순 기준을 \"기존 최고\" 자리에 두었습니다."

    s = pd.read_csv(r7 / "scores.csv")
    s = s[(s.period == "head") & (s["view"] == "all") & (s.target == "NM")]
    s = s.pivot_table(index=["item", "sample"], columns="method", values="mape")
    old = pd.read_csv(o / "old_table.csv").set_index(["item", "target", "view"])
    sample = "served" if "served" in s.index.get_level_values(1) else s.index.get_level_values(1)[0]
    g = lambda i, m: s.loc[(i, sample), m] if m in s else float("nan")
    out["ROUNDS"] = md(["품목", "운영(1차 계열)", "2차 릿지", "4차 결합", "5차 당월 보정", "6차 결합", "7차 결합", "1~7차 최고(서비스)", "8차(g8b)"],
                       [[KO[i], num(old.loc[(i, "NM", "all"), "oper"]), num(g(i, "r2_ridge_heads")), num(g(i, "r4_stack")), num(g(i, "mtd_05")), num(g(i, "r6_stacking")), num(g(i, "r7_served")), num(old.loc[(i, "NM", "all"), "prior"]), num(old.loc[(i, "NM", "all"), "g8b"])] for i in KO]) + (
        "\n\n중간 열은 그 방법이 값을 낸 날만의 오차라 표본이 조금 다릅니다. 정확한 비교는 마지막 두 열끼리만 하세요. 3차는 새로 채택한 식이 없고, 통마늘은 후보가 없어 뺐습니다(운영 4.28).")
    out["DAYS"] = md(["품목", *[b for _, b in VIEWS]], [[KO[i], *[f"{num(old.loc[(i, 'NM', a), 'prior'])} → {num(old.loc[(i, 'NM', a), 'g8b'])}" for a, _ in VIEWS]] for i in KO])

    rows = []
    for _, r in new.iterrows():
        cell = lambda t, r=r: "—" if pd.isna(r[f"{t}_g8"]) else f"{num(r[f'{t}_단순'], 1)} → {num(r[f'{t}_g8'], 1)} {JUDGE[r[f'{t}_판정']]}"
        d23 = "—" if pd.isna(r["NM23_g8"]) else f"{num(r['NM23_단순'], 1)} → {num(r['NM23_g8'], 1)}"
        rows.append([r["품목"], cell("D7"), cell("D30"), cell("NM"), d23, cell("M3"), cell("M6"), num(r["연간_단순"], 1), "—" if pd.isna(r["튼튼한 칸"]) or not r["튼튼한 칸"] else r["튼튼한 칸"], r["상태"]])
    out["NEW"] = md(["품목", "7일 뒤", "30일 뒤", "다음 달", "다음 달(23일)", "3개월", "6개월", "연간(단순)", "튼튼한 칸", "상태"], rows)

    v = pd.read_csv(o / "tables/varieties.csv")
    v = v[~v["품종"].str.contains("대표")]
    rows = []
    for name, q in v.groupby("품종", sort=False):
        q = q.set_index("target")
        rows.append([name, *[f"{num(q.loc[t].simple_mape, 1)} → {num(q.loc[t].cand_mape, 1)} {JUDGE[q.loc[t].decision]} ({int(q.loc[t].blocks)}달)" if t in q.index else "표본 부족" for t in ("D7", "D30", "NM")]])
    out["VAR"] = md(["품종·작형", "7일 뒤", "30일 뒤", "다음 달"], rows)

    rows = []
    for ko in it["품목"]:
        r = it[it["품목"] == ko].iloc[0]
        if r["구분"] == "기존":
            q = fp[fp["품목"] == ko]
            def pick(word, q=q):
                z = q[q["예측 기간"].str.contains(word, regex=False)]
                if z.empty:
                    return "—"
                z = z.iloc[0]
                return num(z["R8 MAPE"] if "8차" in str(z["최종 권장 알고리즘"]) else z["기존 최고 MAPE"], 1)
            nm = pick("다음 달(23일") if ko != "통마늘" else "—"
            rows.append([ko, pick("7일"), pick("30일"), nm, pick("전체 기준일") if ko != "통마늘" else pick("다음 달"), pick("3개월"), pick("6개월"), pick("연간")])
        else:
            best = lambda t, r=r: "—" if pd.isna(r[f"{t}_g8"]) else num(r[f"{t}_g8"] if r[f"{t}_판정"] in ("MET", "IMPROVED") else r[f"{t}_단순"], 1)
            d23 = "—" if pd.isna(r["NM23_g8"]) else num(r["NM23_g8"] if r["NM23_판정"] in ("MET", "IMPROVED") else r["NM23_단순"], 1)
            rows.append([ko, best("D7"), best("D30"), d23, best("NM"), best("M3"), best("M6"), num(r["연간_단순"], 1)])
    out["FINAL"] = md(["품목", "7일", "30일", "다음 달(23일)", "다음 달(전체)", "3개월", "6개월", "연간"], rows)

    met = {t: int((new[f"{t}_판정"] == "MET").sum()) for t in SHORT}
    out["METN"] = ", ".join(f"{SHORT[t]} {n}개" for t, n in met.items()) + "(가지 제외)"
    sl = pd.read_csv(o / "spike_life.csv").set_index(["key", "side"])
    out["LIFE"] = md(["품목", "방향", "사건 수", "7일 변화(중앙값)", "30일 안팎에 복귀", "60일", "90일"],
                     [[ko, {"up": "급등", "dn": "급락"}[sd], int(sl.loc[(k, sd)].events), f"{sl.loc[(k, sd)].size_pct:+.0f}%", *[f"{sl.loc[(k, sd)][f'back{h}_pct']:.0f}%" for h in (30, 60, 90)]]
                      for k, ko in (("onion", "양파"), ("clove", "깐마늘"), ("apple", "사과(후지)"), ("pear", "배(신고)"), ("beef", "한우"), ("pork", "돼지"), ("baechu", "배추"), ("tomato", "토마토"), ("cucumber_dadagi", "오이(다다기)")) for sd in ("up", "dn")])
    lv = pd.read_json(DOCS / "live/forecasts.jsonl", lines=True)
    out["PURE"] = str(int((lv.future_status == "순수 미래").sum()))
    main = dict(zip(it["대표 줄"], it["품목"], strict=True))
    rows = []
    for k, ko in main.items():
        q = lv[lv.series == k].drop_duplicates("target_name", keep="last").set_index("target_name")  # 돼지 30일 뒤는 나중에 더한 g8b(채택 후보)
        if q.empty:
            rows.append([ko, "최근 60일 조사 없음: 예측하지 않음", "", "", "", ""])
            continue
        if it.set_index("품목").loc[ko, "상태"] == "데이터 부족":
            rows.append([ko, f"{num(q.current_price.iloc[0], 0)} {q.unit.iloc[0]}", "자료 부족: 제공하지 않음", "", "", ""])
            continue
        w = it.set_index("품목").loc[ko]
        good = {t: ko == "돼지" and t == "d30" if w["구분"] == "기존" else w[f"{n}_판정"] in ("MET", "IMPROVED") for t, n in (("d7", "D7"), ("d30", "D30"), ("m1", "NM"), ("m3", "M3"))}
        f = lambda t, q=q, good=good: ("" if good[t] else "† ") + num(q.loc[t].predicted_price, 0) + ("" if pd.isna(q.loc[t].lower80) else f" ({num(q.loc[t].lower80, 0)}~{num(q.loc[t].upper80, 0)})")
        p = q.loc["d30"]
        rows.append([ko, f"{num(p.current_price, 0)} {p.unit}", f("d7"), f("d30"), f("m1"), f("m3")])
    out["LIVE"] = md(["품목", "현재 가격", "7일 뒤", "30일 뒤", "다음 달 평균(1월)", "3개월 뒤(3월 평균)"], rows)
    st = {n: [] for n in ("운영 적용 가능", "실전 검증 대기", "백테스트 개선 확인", "추가 연구 필요", "데이터 부족", "기존 방식 유지", "예측 신뢰성 부족")}
    for _, r in it.iterrows():
        st[r["상태"].split("(")[0]].append(r["품목"] + ("(30일 뒤만, 나머지 기간은 기존 방식 유지)" if "(" in r["상태"] else ""))
    out["ITEMS"] = md(["품목", "자료 시작", "조사일", "7일 변동(%)", "생산액(십억원)", "저장성", "상태"],
                      [[r["품목"], r["자료 시작"], f"{int(r['조사일 수']):,}", num(r["D7_현재가격"], 1), "—" if pd.isna(r["생산액(십억원, 2024)"]) else r["생산액(십억원, 2024)"], "—" if pd.isna(r["저장성"]) else r["저장성"], r["상태"]] for _, r in it.iterrows()])
    out["STATUS"] = "\n".join(f"| {k} | {', '.join(x) if x else '없음'} |" for k, x in st.items())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    a = ap.parse_args()
    found = tables(a.out, a.data_dir / "processed/research-r7")
    for src, dst in (("report_template.md", "FARMPRICE_R8_COMPREHENSIVE_REPORT.md"), ("support_template.md", "FARMPRICE_R8_SUPPORT_DOCS.md")):
        text = (DOCS / src).read_text(encoding="utf-8")
        for k, x in found.items():
            text = text.replace("{{" + k + "}}", x)
        assert not re.search(r"\{\{\w+\}\}", text)
        (DOCS / dst).write_text(text, encoding="utf-8")
        print(dst, len(text))
