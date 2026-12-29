"""10차 통합 보고서를 결과 파일의 숫자로 채워 쓴다. 본문은 docs/research/round10/report_template.md를 고친다.

    python scripts/research/r10/write10.py --w <작업 폴더> --home <정식 실행 폴더>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8")]
from series8 import ITEM32

DOCS = HERE.parents[2] / "docs/research/round10"
KO = {v: k for k, v in ITEM32.items()} | {"bulb": "통마늘"}
FIVE = ["삼겹살", "목심", "앞다리", "뒷다리", "등심"]


def md(t: pd.DataFrame, digits: int = 2) -> str:
    f = lambda v: "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:,.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns), *("| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False))])


def first(t: pd.DataFrame) -> str:
    t = t.copy()
    t["실전 채점 건수"] = t["실전 채점 건수"].astype(int)
    oper = t["기존 운영 MAPE"].map(lambda v: "없음" if pd.isna(v) else f"{v:.2f}")
    return md(pd.DataFrame({"품목": t["품목"], "예측 기간": t["예측 기간"], "기존 운영 MAPE": oper, "R1~R9 최고 MAPE": t["R1~R9 최고 MAPE"], "R10 MAPE": t["R10 MAPE"], "절대 개선폭(%p)": t["절대 개선폭(%p)"].map(lambda v: "—" if pd.isna(v) else f"{v + 0:+.2f}"), "상대 개선율": t["상대 개선율(%)"].map(lambda v: "—" if pd.isna(v) else f"{v:+.1f}%"),
                            "목표 MAPE": t["목표 MAPE"], "목표 달성 여부": t["목표 달성 여부"], "실전 채점 건수": t["실전 채점 건수"], "신뢰 수준": t["신뢰 수준"], "최종 권장 모델": t["최종 권장 모델"].fillna("—")}))


def tables(w: Path, home: Path) -> dict[str, str]:
    r = lambda n: pd.read_csv(w / f"r10/{n}.csv")
    ex, new, va, bm = (r(f"tables/{n}") for n in ("existing", "new", "varieties", "best_model"))
    T = {"first": first(ex), "new": first(new)}
    ops = r("vs_ops10")
    lab = {"D7": "7일 뒤", "D30": "30일 뒤", "NM": "다음 달(23일)", "M3": "3개월", "M6": "6개월"}
    ops["order"] = ops.item.map({k: i for i, k in enumerate(["onion", "clove", "apple", "pear", "beef", "pork"])}) * 10 + ops.target.map({k: i for i, k in enumerate(lab)})
    ops = ops.sort_values("order")
    T["vsops"] = md(pd.DataFrame({"품목": ops.item.map(KO), "기간": ops.target.map(lab), "지금 운영": ops.oper_mape, "R10": ops.final_mape, "오차 감소율": ops.gain_pct.map("{:.1f}%".format), "차이의 90% 구간(%p)": [f"{a:+.2f}~{b:+.2f}" for a, b in zip(ops.ci_low, ops.ci_high)], "Holm p": ops.holm_p.map("{:.3f}".format), "이긴 해": ops.years_won}))
    o = r("head10_old")
    a = o[(o.target == "NM") & (o["view"] == "all")].set_index("item")
    b = o[(o.target == "NM") & (o["view"] == "d23")].set_index("item")
    hist = {"onion": ("11.61", "—", "9.16", "11.17", "9.38", "9.45", "9.99", "9.50"), "clove": ("3.10", "—", "2.41", "2.93", "2.51", "2.44", "2.69", "2.39"), "apple": ("10.74", "—", "7.75", "8.45", "8.13", "10.12", "9.99", "9.73"), "pear": ("10.95", "—", "8.52", "9.10", "8.46", "8.92", "8.95", "8.53"), "beef": ("3.92", "2.54", "—", "3.10", "2.85", "3.12", "2.81", "2.62"), "pork": ("5.38", "—", "—", "5.05", "4.65", "4.64", "4.39", "4.39")}
    T["history"] = md(pd.DataFrame([{"품목": KO[k], **dict(zip(("운영(1차)", "2차", "4차", "5차", "6차", "7차", "8차", "9차"), v)), "**10차**": a.final_mape[k], "23일 기준: 1~9차 최고 → 10차": f"{b.best9_mape[k]:.2f} → {b.final_mape[k]:.2f}"} for k, v in hist.items()]))
    p = r("head10_pool")
    p = p[((p["view"] == "all") & p.target.isin(["D7", "D30", "M3", "M6"])) | ((p["view"] == "d23") & (p.target == "NM"))]
    g = p.assign(a=(p.final_mape / p.r9_mape_ - 1) * 100, b=(p.final_mape / p.simple_mape - 1) * 100, c=(p.final_mape / p.best9_mape - 1) * 100, win=p.final_mape < p.simple_mape).groupby("target")
    s = pd.DataFrame({"줄 수": g.size(), "9차 결합": g.a.median(), "가장 나은 단순 방법(사후)": g.b.median(), "1~9차 최고(사후)": g.c.median(), "단순 방법을 이긴 줄": g.win.mean() * 100}).loc[list(lab)]
    T["relative"] = md(pd.DataFrame({"예측 기간": [lab[i] for i in s.index], "줄 수": s["줄 수"].astype(int), **{c: s[c].map("{:+.1f}%".format) for c in s.columns[1:4]}, "단순 방법을 이긴 줄": s["단순 방법을 이긴 줄"].map("{:.0f}%".format)}))
    v = va.assign(n=va["예측 기간"]).pivot_table(index="품종·작형", columns="n", values=["R1~R9 최고 MAPE", "R10 MAPE"], sort=False)
    cols = ["7일 뒤", "30일 뒤", "다음 달(23일 기준)", "3개월 뒤"]
    T["varieties"] = md(pd.DataFrame({"품종·작형": v.index, **{c + ": 1~9차 → 10차": [("—" if pd.isna(x) else f"{x:.1f} → {y:.1f}") for x, y in zip(v["R1~R9 최고 MAPE"][c], v["R10 MAPE"][c])] for c in cols}}))
    T["best_model"] = md(bm[["ko", "d7", "d30", "m1", "m3", "m6"]].rename(columns={"ko": "품목", "d7": "7일", "d30": "30일", "m1": "다음 달", "m3": "3개월", "m6": "6개월"}))
    c = r("cutcmp10")
    c = c.sort_values("view", kind="stable")
    T["cuts"] = md(pd.DataFrame({"기준일": c["view"], "부위": c.part, "지난달 값 그대로": c["last"], "9차 식(공개일 준수)": c.avg9, "**10차**": c.c10, "차이의 90% 구간(%p)": [f"{x:+.2f}~{y:+.2f}" for x, y in zip(c.c10_ci_low, c.c10_ci_high)], "이긴 해": c.c10_years, "참고: 당월을 안다고 친 9차 식": c.avg9_knows_month}))
    k = r("cut10_2026-11_scores")
    k = k[(k["view"] == "월요일") & (k.parts == "전체")]
    wl = {"w7": "7일 뒤가 든 주", "w14": "14일 뒤가 든 주", "w30": "30일 뒤가 든 주", "m0": "이번 달", "m1": "다음 달", "m3": "3개월 뒤", "m6": "6개월 뒤"}
    T["cut_horizon"] = md(pd.DataFrame({"대상": k.target.map(wl), "아는 마지막 값 그대로": k["last"], "계절 규칙": k.season, "**10차**": k.c10, "정답 수(주 또는 달)": k.goals}))
    b1 = r("cut10_beef1+_2026-11_scores")
    b1 = b1[b1.parts == "전체"]
    T["beef_cuts"] = md(pd.DataFrame({"기준일": b1["view"], "대상": b1.target.map(wl), "지난달 값 그대로": b1["last"], "계절 규칙": b1.season, "**10차**": b1.c10}))
    z = r("cut_pass10").set_index(["part", "side"])
    T["pass"] = md(pd.DataFrame([{"부위": x, **{f"{'오를' if s == '오를 때' else '내릴'} 때 {n}주": f"{z.loc[(x, s), f'after_{n}w'] * 100:.0f}%" for s in ("오를 때", "내릴 때") for n in (1, 4, 8)}} for x in ["삼겹살", "목심", "앞다리", "뒷다리", "등심", "안심", "갈비", "항정살", "가브리살"]]))
    q = r("spike_error10")
    T["spike_err"] = md(pd.DataFrame({"대상": q.target.map({"d7": "7일 뒤", "d30": "30일 뒤", "m1": "다음 달"}), "구간": q.group, "예측 수": q.n.map("{:,}".format), "현재 가격 유지": q.now, "9차": q.r9, "**10차**": q.c10, "9차 대비": q.vs_r9_pct.map("{:+.1f}%".format)}))
    q = r("head10_spike")
    g = q.groupby(["target", "side"])
    T["auc"] = md(pd.DataFrame([{"대상": {"D7": "7일", "D30": "30일", "NM": "다음 달"}[t], "사건": "급등" if s == "up" else "급락", "AUC 가운데 값(10차)": x.auc.median(), "9차": x.auc_r9.median(), "0.85 이상인 줄": f"{(x.auc >= 0.85).sum()}/{len(x)}", "경보가 맞은 비율": f"{x.precision_pct.median():.0f}%", "잡아낸 비율(재현율)": f"{x.recall_pct.median():.1f}%"} for (t, s), x in g]), 3)
    q = r("head10_range").query("space == 'pool'").groupby("target")
    T["range"] = md(pd.DataFrame([{"대상": t, "50% 범위 포함률": x.cov50.mean(), "80%": x.cov80.mean(), "90%": x.cov90.mean(), "80% 범위의 폭(현재가의 %)": x.width80_pct.mean(), "75~85% 안인 줄": f"{x.cov80.between(75, 85).mean() * 100:.0f}%"} for t in ("D7", "D30", "NM", "M3", "M6", "M12") for x in [q.get_group(t)]]), 1)
    q = r("head10_direction_cal")
    q = q[q.target.isin(["D30"])].pivot_table(index="bin", columns="side", values=["mean_prob", "observed", "n"], sort=False)
    T["direction"] = md(pd.DataFrame({"말한 확률의 칸": [i.replace("(", "").replace("]", "").replace(", ", "~") for i in q.index], "오름: 말한 확률": q["mean_prob"]["up"], "오름: 실제": q["observed"]["up"], "내림: 말한 확률": q["mean_prob"]["dn"], "내림: 실제": q["observed"]["dn"]}), 1)
    q = r("head10_stale").query("horizon == 'D30'").groupby("gap_days")[["interp10", "cap9", "now"]].mean().reset_index()
    T["stale"] = md(q.rename(columns={"gap_days": "자료가 묵은 날수", "interp10": "**10차**", "cap9": "9차 방식", "now": "현재 가격 유지"}))
    q = r("market_share").rename(columns={"key": "품목"})
    q = q[q["품목"].isin(KO)].assign(품목=lambda d: d["품목"].map(KO))
    T["share"] = md(q, 0)
    q = r("market_lead").groupby("market").median(numeric_only=True).reset_index()
    T["lead"] = md(pd.DataFrame({"시장": q.market, "그 시장이 가락 쪽으로 따라간 몫(한 주)": q.other_moves_to_garak.map(lambda v: f"{v * 100:.0f}%"), "가락이 그 시장 쪽으로 따라간 몫": q.garak_moves_to_other.map(lambda v: f"{v * 100:.0f}%"), "가락이 하루 앞섬(상관)": q.corr_garak_leads_1d, "그 시장이 하루 앞섬(상관)": q.corr_other_leads_1d}))
    q = r("market_fc").groupby(["scope", "days"])[["recent", "last_year", "ly_x_recent", "mean3"]].mean().reset_index()
    T["volume_fc"] = md(q.rename(columns={"scope": "범위", "days": "앞으로 며칠", "recent": "최근 값 그대로", "last_year": "작년 같은 때", "ly_x_recent": "작년 × 최근 추세", "mean3": "셋의 평균"}), 1)
    q = r("market_value").query("key == '전체'")
    T["volume_value"] = md(pd.DataFrame({"대상": q.target.map({"d7": "7일 뒤", "d30": "30일 뒤", "m1": "다음 달"}), "가격만(10차)": q.c10, "가락 물량 추가": q.garak_only, "여섯 시장 물량 추가": q.six_markets, "여섯 시장: 차이의 90% 구간(%p)": [f"{a:+.2f}~{b:+.2f}" for a, b in zip(q.six_markets_ci_low, q.six_markets_ci_high)]}))
    q = r("supply_steps")
    T["steps"] = md(pd.DataFrame({"한 주 물량 변화(전년 대비)": q.b, "주 수": q.weeks.map("{:,}".format), "같은 주 가격(가운데)": q.price_same_week.map("{:+.1f}%".format), "열에 한 번은 이보다 오름": q.price_p90.map("{:+.0f}%".format), "그 뒤 4주(가운데)": q.price_after4.map("{:+.1f}%".format)}))
    q = r("supply_price").sort_values("price_per_volume")
    q = q[q.key.isin(KO)]
    T["elastic"] = md(pd.DataFrame({"품목": q.key.map(KO), "물량 10% 늘 때 함께 움직인 가격": (q.price_per_volume * 10).map("{:+.1f}%".format), "같은 주 상관": q.corr_same_week, "한 주 뒤 상관": q.corr_after_1w, "물량과 가격이 같은 쪽으로 간 주": q.opposite_pct.map("{:.0f}%".format), "가락·다른 시장 물량의 상관": q.garak_rest_corr}))
    q = r("market_origin")
    q = q[q.key.isin(KO)]
    T["origin"] = md(pd.DataFrame({"품목": q.key.map(KO), "큰 산지 셋": [", ".join(x for x in (a, b, c) if isinstance(x, str)) for a, b, c in zip(q.top1, q.top2, q.top3)], "1위 산지의 몫": q.top1_pct.map("{:.0f}%".format), "셋의 몫": q.top3_pct.map("{:.0f}%".format)}))
    q = r("demand_fc")
    names = {"csi": "소비자심리지수", "food_retail": "음식료품 소매판매", "food_service": "음식점업 생산지수", "mart": "대형마트 판매지수", "panel_kg": "가구 구매량(소비자 패널)", "panel_won": "가구 구매액(소비자 패널)", "sales_kg": "육류 판매량", "sales_won_kg": "육류 판매 단가"}
    sp = {"all": "전체", "beef": "쇠고기", "pork": "돼지고기", "pork_import": "수입 돼지고기"}
    T["demand_fc"] = md(pd.DataFrame({"수요 자료": q.name if False else [f"{sp[s]} {names[n]}" if s != "all" else names[n] for s, n in zip(q.species, q["name"])], "몇 달 뒤": q.months_ahead, "마지막 값 그대로": q["last"], "작년 같은 달": q.same_ly, "작년 × 최근 추세": q.ly_x_recent}), 1)
    q = r("demand_value")
    g = q.groupby("source")
    T["demand_value"] = md(pd.DataFrame([{"수요 자료": names[s], "칸 수": len(x), "평균 오차 변화(%p)": f"{x.diff_pp.mean():+.2f}", "구간까지 줄어든 칸": int((x.ci_high < 0).sum()), "구간까지 늘어난 칸": int((x.ci_low > 0).sum())} for s, x in g]))
    e = r("econ10").query("cost_level == '보통'")
    e = e[(e.user != "소매점") & ~e.user.str.contains("부위")].drop_duplicates(["user", "ko"])
    e = e[(e.forecast_pct != 0) | (e.acted_pct > 0)]
    T["econ"] = md(pd.DataFrame({"사용자": e.user.replace({"음식점": "음식점·소매점"}), "품목": e.ko.str.split("(").str[0], "가정한 비용": e.cost_pct.map("{:.1f}%".format), "예측 없는 최선 규칙": e.plain_pct.map("{:.2f}%".format), "예측 규칙": e.forecast_pct.map("{:.2f}%".format), "미래를 다 안다면": e.oracle_pct.map("{:.2f}%".format), "추가 이득(%p)": e.extra_pp.map("{:+.2f}".format), "90% 구간": [f"{a:+.2f}~{b:+.2f}" for a, b in zip(e.ci_low, e.ci_high)], "가장 나쁜 달": e.worst_month_pct.map(lambda v: "—" if pd.isna(v) else f"{v:.1f}%")}))
    h = r("hypo10_sum").fillna("")
    f0 = lambda v: "" if v == "" else f"{float(v):.0f}"
    T["hypo"] = md(pd.DataFrame({"가설": h.hypothesis, "칸": h["칸"].map(f0), "확인": h["확인"].map(f0), "구간만 통과": h["구간만 통과"].map(f0), "나음(불확실)": h["나음(불확실)"].map(f0), "비김": h["비김"].map(f0), "나쁨": h["나쁨"].map(f0)}).iloc[:-1])

    h = r("head10_pool").query("view == 'all' and key in @KO")
    names = {"D1": "1일 뒤", "D3": "3일", "D7": "7일", "D14": "14일", "D30": "30일", "A7": "앞 7일 평균", "A30": "앞 30일 평균", "CM": "이번 달", "NM": "다음 달", "M2": "2개월", "M3": "3개월", "M6": "6개월", "M12": "12개월"}
    x = h.pivot_table(index="key", columns="target", values="final_mape").reindex(list(ITEM32.values()))[list(names)].rename(columns=names)
    x.insert(0, "품목", [KO[k] for k in x.index])
    T["all_horizons"] = "R10의 MAPE(%), 전체 기준일입니다. 일별 가격 줄 기준이라 첫 페이지와 다를 수 있습니다. \"—\"는 표본이 모자란 칸입니다.\n\n" + md(x.dropna(thresh=2), 1)
    from score10 import pool_rows, views

    e = pool_rows(w, pd.read_parquet(w / "r10/pred10.parquet").query("target == 'm1'"))
    e = e[(e.block >= "2022-01") & (e.block <= "2026-11") & e.y.notna() & e.c10.notna() & e.key.isin(KO)]
    rows = []
    for k in ITEM32.values():
        q = views(e[e.key == k], "m1").get("d23", pd.DataFrame()) if (e.key == k).any() else pd.DataFrame()
        if len(q) < 8:
            continue
        m = h[(h.key == k) & (h.target == "NM")]["final"].iat[0] if len(h[(h.key == k) & (h.target == "NM")]) else "c10"
        f, a = np.exp(q.now_level + q[m]), np.exp(q.now_level + q.y)
        z = (f / a - 1).abs() * 100
        rows.append({"품목": KO[k], "달 수": len(q), "MAPE": z.mean(), "중앙값": z.median(), "WAPE": (f - a).abs().sum() / a.sum() * 100, "MAE(원)": f"{(f - a).abs().mean():,.0f}", "RMSE(원)": f"{((f - a) ** 2).mean() ** 0.5:,.0f}", "가장 큰 10%의 평균 오차": z[z >= z.quantile(0.9)].mean(), "방향 적중": f"{(np.sign(q[m]) == np.sign(q.y)).mean() * 100:.0f}%"})
    T["other_metrics"] = md(pd.DataFrame(rows), 1)

    live = pd.read_csv(home / "reports/live_summary.csv")
    T["live"] = md(pd.DataFrame({"차수": live["round"], "상태": live.future_status, "기간": live.target_name.replace({"d1": "1일 뒤", "d3": "3일 뒤"}), "모델": live.model.replace({"g8": "8차(g8)", "now_kept": "현재 가격 유지"}), "채점 수": live.scored, "MAPE": live.mape}))
    wt = pd.read_csv(home / "reports/live_waiting.csv")
    T["waiting"] = md(wt.groupby(list(wt.columns[:-1])).sum(numeric_only=True).reset_index() .rename(columns={"round": "차수", "records": "기록", "scored": "채점"}) if wt.shape[1] > 2 else wt)
    s = pd.read_csv(home / "service/latest.csv")
    s = s[(s.kind == "price") & s.series.isin(ITEM32.values()) & s.target_name.isin(["d7", "d30", "m1"])]
    rows = []
    for k in ITEM32.values():
        g = s[s.series == k].set_index("target_name")
        if g.empty:
            continue
        x = {"품목": KO[k], "마지막 조사": g.observed_at.iat[0], "단위": g.unit.iat[0].replace("원/", ""), "현재": f"{g.current_price.iat[0]:,.0f}"}
        for t, n in (("d7", "7일 뒤"), ("d30", "30일 뒤"), ("m1", "다음 달 평균")):
            x[n + "(80% 범위)"] = f"{g.predicted_price[t]:,.0f} ({g.low80[t]:,.0f}~{g.high80[t]:,.0f})" if t in g.index and np.isfinite(g.low80[t]) else "—"
        x["30일 뒤 오름/내림 확률"] = f"{g.p_up['d30'] * 100:.0f}% / {g.p_down['d30'] * 100:.0f}%" if "d30" in g.index and np.isfinite(g.p_up["d30"]) else "—"
        rows.append(x)
    T["latest"] = md(pd.DataFrame(rows))
    c = [json.loads(x) for x in (home / "ledger/forecasts.jsonl").open(encoding="utf8")]
    c = pd.DataFrame([{"부위": x["series"].split(":")[1], "t": x["target_name"], "v": (x["prices"]["final10"] / x["prices"]["now"] - 1) * 100} for x in c if x["kind"] == "cut" and x["basis"] == "발행일 기준"])
    c = c.pivot_table(index="부위", columns="t", values="v").reset_index()
    T["latest_cuts"] = md(pd.DataFrame({"부위": c["부위"], **{wl[t]: c[t].map("{:+.1f}%".format) for t in wl if t in c}}))
    for k, v in json.loads((home / "service/status.json").read_text())["counts"].items():
        T[f"count_{k}"] = str(v)
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--home", type=Path, required=True)
    a = ap.parse_args()
    T = tables(a.w, a.home)
    for src, dst in (("report_template.md", "FARMPRICE_R10_COMPREHENSIVE_REPORT.md"), ("support_template.md", "FARMPRICE_R10_SUPPORT_DOCS.md")):
        if (DOCS / src).exists():
            text = (DOCS / src).read_text(encoding="utf8")
            miss = {m for m in re.findall(r"\{\{(\w+)\}\}", text) if m not in T}
            assert not miss, miss
            (DOCS / dst).write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: T[m[1]], text), encoding="utf8")
            print(dst, len(text))
    if "--show" in sys.argv:
        print(T)
