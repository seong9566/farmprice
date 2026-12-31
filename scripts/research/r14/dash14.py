"""대시보드 세 개(HTML 한 파일씩). 이미 계산해 둔 결과만 싣는다.

    python dash14.py global|forecast|replay --out <파일>
"""

import argparse
import json

import numpy as np
import pandas as pd
from common14 import C, HERE, KO, OUT, SIX, W, ape, month_of

ITEM = {"onion": "양파", "garlic": "마늘", "apple": "사과", "pear": "배", "potato": "감자", "beef": "소고기", "pork": "돼지고기"}
KR1 = {"onion": "onion", "garlic": "clove", "apple": "apple_rep", "pear": "pear_rep", "potato": "potato", "beef": "beef", "pork": "pork"}
EX = {"last": "마지막 값", "g8": "8차 전역 모델", "r9": "9차 전역 모델", "A": "10차 최종", "c10": "10차 결합", "g10": "10차 전역 모델", "o10": "10차 품목 모델", "path12": "12차 경로 모델", "tab12": "12차 표 모델", "C11": "11차 물량 보정", "F11": "11차 수급 모델", "D11": "11차 결합", "A11": "11차 기준", "ridge13": "13차 릿지", "tree13": "13차 나무", "mem_own": "13차 자기 기억", "mem_cat": "13차 부류 기억", "o_oper": "운영 모델(1차)", "o_base_now": "지금 값 기준", "o_seas_now": "평년 계절", "o_season_half": "계절 절반", "o_ridge": "7차 릿지", "o_ridge_e": "7차 릿지(확장)", "o_lgbm": "7차 나무", "o_lgbm_e": "7차 나무(확장)", "o_r4_ridge": "4차 릿지", "o_r4_lgbm": "4차 나무", "o_r4_stack": "4차 결합", "o_r6_adapt_smooth": "6차 적응 결합", "o_r6_fixed_share": "6차 고정 몫", "o_r6_stacking": "6차 쌓기", "o_ma7": "7일 평균", "o_ma30": "30일 평균", "o_mtd": "이달 평균", "o_mtd_05": "이달 평균 절반", "o_S_last": "마지막 값(이달)", "o_r2_ridge_heads": "2차 두수 릿지", "o_fm": "사전 학습 시계열 모델", "o_r7_stack": "7차 결합", "liv12": "12차 경매 모델", "liv12_plain": "12차 경매 모델(단순)", "r2": "2차 모델", "mix12": "12차 결합"}
num = lambda s, n=2: [None if v is None or v != v or not np.isfinite(v) else round(float(v), n) for v in s]
won = lambda s: [None if v != v else round(float(np.exp(v)), 0 if v > 6.9 else 1) for v in np.asarray(s, float)]
rec = lambda d, n=2: [{k: (None if isinstance(v, float) and not np.isfinite(v) else round(float(v), n) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v) for k, v in r.items()} for r in d.to_dict("records")]
rd = lambda n: pd.read_csv(OUT / f"{n}.csv")
hide = lambda key, m: key == "pork" and "2019-07" <= m <= "2021-10"          # 재배포 조건을 확인하지 못한 구간


def monthly() -> pd.DataFrame:
    """나라·품목마다 달 평균 지수(로그)."""
    from transfer14 import GROUP
    f = pd.read_parquet(OUT / "index14.parquet", columns=["country", "item", "t", "p"])
    f["i"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"])
    f = f[f.i.isin(ITEM) & ((f.country != "KR") | (f["item"] == f.i.map(KR1)))]
    f["m"] = month_of(f.t).astype(str)
    f = f[~((f.country == "KR") & (f.i == "pork") & f.m.between("2019-07", "2021-10"))]
    return f.groupby(["i", "country", "m"], as_index=False).p.mean()


def events(doc_only: bool = True) -> list[dict]:
    e = pd.read_parquet(OUT / "events14.parquet")
    if doc_only:
        e = e[~e.출처.str.contains("GHCN")]
    e = e.sort_values("공개일")
    out = []
    for (b, s), g in e.groupby(["묶음", "설명"], sort=False):
        r = g.iloc[0]
        out.append({"나라": r.나라, "종류": r.종류, "발생": str(r.발생일.date()), "공개": str(r.공개일.date()), "끝": None if pd.isna(r.끝) else str(r.끝)[:10], "품목": sorted({ITEM.get(x, x if x != "all" else "모든 품목") for x in g.품목}), "코드": sorted(set(g.품목)), "반응3": {x: round(float(np.expm1(v)) * 100, 1) for x, v in zip(g.품목, g.계절뺀3) if np.isfinite(v)}, "설명": r.설명, "출처": r.출처, "믿음": r.믿음, "묶음": b})
    return out


def world() -> dict:
    a = json.load(open(OUT / "atlas14.json"))
    m = monthly()
    m = m[m.m >= "2004-01"]
    mon = sorted(m.m.unique())
    P = {i: {c: num(g.set_index("m").p.reindex(mon), 3) for c, g in q.groupby("country")} for i, q in m.groupby("i")}
    cov = rd("coverage14")
    cov["끝"], cov["처음"] = cov.끝.astype(int), cov.처음.astype(int)
    c = cov.groupby("country").agg(품목=("item", "nunique"), 칸=("칸", "sum"), 처음=("처음", "min"), 끝=("끝", "max")).reset_index()
    ev = pd.read_parquet(OUT / "events14.parquet")
    w = ev[ev.출처.str.contains("GHCN")].drop_duplicates(["묶음", "나라", "종류", "공개일"])
    w = w.groupby(["나라", "종류", w.공개일.dt.year.rename("해")]).size().rename("수").reset_index()
    un = rd("unseen14_1")
    ct = rd("country14") if (OUT / "country14.csv").exists() else pd.DataFrame()
    h1 = rd("h1_14")
    for k in ("모델", "견줌"):
        h1[k] = h1[k].str.replace("tree|", "").str.replace("ridge|", "선형 ")
    return {"atlas": a, "월": mon, "지수": P, "품목": ITEM, "보유": rec(c), "앞뒤": rec(rd("lead14")), "닮음": rec(rd("similar14")), "기여": rec(ct), "처음": rec(un), "전후": rec(h1[["h", "모델", "견줌", "cand", "ref", "gain_pct", "p", "p_holm", "나빠진 가격(%)", "5% 넘게 나빠진 가격", "여섯 품목 이득(%)", "양파 이득(%)", "깐마늘 이득(%)", "사과 이득(%)", "배 이득(%)", "한우 이득(%)", "돼지 이득(%)", "판정"]]), "사건": events(), "기상": rec(w), "자료": DATA}


DATA = [["대한민국", "aT 도매가, 축산물품질평가원 경락가", "썼음"], ["인도", "AGMARKNET 일별 시장 가격(공개 사본, 2001~2026)", "썼음"], ["멕시코", "SNIIM 도매시장 주별 가격", "썼음"], ["스리랑카", "HARTI 주별 도매가", "썼음"], ["유럽 18개 나라", "유럽연합 농식품 자료 포털(과일·채소·돼지·소)", "썼음"], ["미국", "농무부 AMS 도매 보고서 정리본(감자 등 일부)", "썼음"], ["전 세계", "FAOSTAT 생산·값·식품수지(공개 사본)", "썼음"], ["전 세계", "미국 해양대기청 GHCN 날씨", "썼음"], ["필리핀", "세계식량계획 가격", "받았으나 줄이 짧아 뺌"], ["인도네시아", "정부 가격 정보", "쓸 만한 긴 자료를 못 구함"], ["일본", "농림수산성, e-Stat, 도쿄 도매시장", "접속 막힘"], ["중국", "농업농촌부, 농산물 가격 사이트", "접속 막힘"], ["대만", "농업부 농산물 시세", "접속 막힘"], ["미국", "농무부 NASS·FAS·MARS·ERS", "접속 막힘"], ["전 세계", "UN Comtrade 짝 무역, OECD, 국제통화기금", "접속 막힘"], ["베트남·태국·캐나다·브라질·아르헨티나·칠레·호주·뉴질랜드", "나라별 정부 가격", "이번에 긴 도매가를 확보하지 못함(생산 통계만)"]]


def nm_months() -> dict:
    """여섯 품목 다음 달 예측: 달마다 차수별 값, 전문가, 뺀 전문가, 닮은 과거."""
    from live14 import past_like
    from transfer14 import GROUP
    d = pd.read_parquet(OUT / "final14_NM.parquet")
    x = pd.read_parquet(OUT / "failx_NM.parquet")
    b = pd.read_parquet(OUT / "prob14.parquet")
    b = b[b.target == "NM"]
    raw = pd.read_parquet(W / "r13/final_NM.parquet")
    f = pd.read_parquet(OUT / "table14.parquet", columns=["country", "item", "t", "p", "c1", "c4", "c12", "c48", "norm", "volr", "vol", "y1"])
    f["grp"], f["_kr"] = np.where(f.country == "KR", f["item"].map(GROUP), f["item"]), f.country == "KR"
    v = f.vol.clip(0.005, 0.5)
    for i, c in enumerate(("c1", "c4", "c12", "c48", "norm"), 1):
        f[f"n{i}"] = (f[c] / v / {1: 1, 2: 2, 3: 3.5, 4: 6, 5: 5}[i]).clip(-4, 4).fillna(0)
    f["n6"] = f.volr.fillna(0)
    rep = {"apple": "apple_rep", "pear": "pear_rep"}
    out = {}
    for i in SIX:
        g = d[(d["item"] == i) & (d.goal >= "2018-01") & (d.goal <= "2026-11")].sort_values("goal").reset_index(drop=True)
        r = raw[raw["item"].astype(str) == i].set_index("goal")
        q = b[b["item"] == i].drop_duplicates("goal").set_index("goal")
        z = f[(f["item"] == rep.get(i, i)) | (f.grp == GROUP[rep.get(i, i)])]
        rows = []
        for k in g.itertuples():
            m = k.goal
            if hide(i, m) or hide(i, str(pd.Period(m, "M") - 1)):
                continue
            e = x[(x["item"] == i) & (x.goal == m)].sort_values("rhat")
            keep = int(np.floor(len(e) * 0.5))
            t0 = pd.Timestamp(k.date)
            zz = z.assign(_t0=t0.year * 48 + (t0.month - 1) * 4 + 2)
            Q = q.loc[m] if m in q.index else None
            now = k.now if np.isfinite(k.now) else np.nan
            rows.append({"월": m, "본날": str(t0.date()), "실제": won([k.actual])[0], "지금": won([now])[0], "12차": won([k.r12])[0], "13차": won([k.r13])[0], "14차": won([k.r14])[0], "해외": won([getattr(k, "T14", np.nan)])[0], "범위": None if Q is None else won([Q["q0.025"], Q["q0.1"], Q["q0.25"], Q["q0.75"], Q["q0.9"], Q["q0.975"]]),
                         "확률": None if Q is None else num([Q["p_오름0"], Q["p_오름5"], Q["p_내림5"], Q["p_오름10"], Q["p_내림10"]], 2),
                         "전문가": [[EX.get(a, a), won([r[a].get(m, np.nan)])[0] if a in r else None, round(float(w), 1) if w == w else None, round(float(p), 2) if p == p else None, int(n < keep)] for n, (a, w, p) in enumerate(zip(e.expert, e.e, e.phat))],
                         "닮음": [[y["나라"], y["품목"], y["때"], y["뒤 한 달(%)"]] for y in past_like(rep.get(i, i), zz)] if m >= "2022-01" else []})
        out[i] = rows
    return out


def rounds() -> dict:
    """같은 달만 골라 차수마다의 다음 달 오차."""
    d = pd.read_parquet(W / "r13/final_NM.parquet")
    d["item"] = d["item"].astype(str)
    z = pd.read_parquet(OUT / "final14_NM.parquet")[["item", "goal", "r14"]]
    d = d.merge(z, on=["item", "goal"], how="left")
    c = {"운영(1차)": "o_oper", "2차": "o_r2_ridge_heads", "4차": "o_r4_stack", "6차": "o_r6_adapt_smooth", "7차": "o_r7_stack", "8차": "g8", "9차": "r9", "10차": "A", "11차": "C11", "12차": "r12", "13차": "r13", "14차": "r14"}
    out = {}
    for i in SIX:
        g = d[(d["item"] == i) & d.goal.between(*C) & d.actual.notna()]
        use = [k for k, v in c.items() if v in g and g[v].notna().sum() >= 45]
        g = g.dropna(subset=[c[k] for k in use])
        out[i] = {"n": len(g), **{k: round(float(ape(g[c[k]], g.actual).mean()), 2) for k in use}}
    return out


def forecast() -> dict:
    L = pd.concat([pd.read_parquet(OUT / f"long_{h}.parquet") for h in range(1, 13)])
    rep = {"onion": "onion", "clove": "clove", "apple_rep": "apple", "pear_rep": "pear", "beef": "beef", "pork": "pork"}
    L = L[L["item"].isin(rep)]
    L["k"], L["goal"] = L["item"].map(rep), (month_of(L.t) + L.h).astype(str)
    van = {}
    for (k, g), q in L[(L.goal >= "2022-01") & (L.goal <= "2027-11")].groupby(["k", "goal"]):
        q = q.sort_values("h")
        a = (q.p + q.y).dropna()
        van.setdefault(k, {})[g] = {"h": q.h.tolist(), "예측": won(q.p + q["tree|함께"]), "계절": won(q.p + q["계절"]), "실제": won([a.mean()])[0] if len(a) else None}
    d30 = pd.read_parquet(OUT / "prob14.parquet")
    d30 = d30[(d30.target == "D30") & (d30.goal >= "2022-01")].sort_values("date")
    day = {}
    for i, g in d30.groupby("item"):
        g = g.iloc[::3]
        g = g[~pd.Series([hide(i, x) for x in g.goal], g.index)]
        day[i] = {"날": [str((t + pd.Timedelta(days=30)).date()) for t in g.date], "실제": won(g.actual), "12차": won(g.r12), "14차": won(g.r14), "lo": won(g["q0.1"]), "hi": won(g["q0.9"])}
    r = pd.read_parquet(OUT / "risk_30.parquet", columns=["key", "date", "now", "thr", "p_zz_up", "p_zz_dn", "zz_up", "zz_dn", "tdn"])
    r = r[(r.thr == "품목별") & r.key.isin(SIX) & (r.date >= "2022-01-01")].sort_values("date")
    al = pd.read_parquet(OUT / "risk14_alarms.parquet")
    al = al[(al.h == 30) & (al.thr == "품목별") & (al.need == 0.5) & al.key.isin(SIX)]
    risk = {}
    for i, g in r.groupby("key"):
        g = g.iloc[::3]
        a = al[al.key == i].sort_values("day")
        risk[i] = {"문턱": round(float(np.expm1(g.tdn.iloc[0])) * 100), "날": [str(t.date()) for t in g.date], "값": won(g.now), "오름": num(g.p_zz_up), "내림": num(g.p_zz_dn), "경보": [[str(pd.Timestamp(x.day, unit="D").date()), int(x.dir), int(x.hit), None if x.lead != x.lead else int(x.lead)] for x in a.itertuples()]}
    f = rd("final14")
    ev = rd("risk14_event")
    ev = ev[(ev.문턱 == "품목별")]
    e = [x for x in events() if x["나라"] == "KR"]
    cov = rd("prob14")[["item", "target", "포함 50%", "포함 80%", "포함 90%", "포함 95%", "폭 80%", "13차 포함 80%", "13차 폭 80%"]]
    led = [json.loads(x) for x in open(OUT / "live/forecasts.jsonl")]
    lv = [{"품목": x["name"], "기간": x["target_start"][:7], "지금": x["current_price"], **x["prices"], "고른 것": x["final"], "전문가": x["coverage"], "80%": x["interval"]["80%"], "발행": x["issued_at"]} for x in led if x["series"] in SIX and x["target_name"] == "m1"]
    from fail14 import load as _  # noqa: F401  (전문가 정의가 같은지 확인용)
    return {"ko": {k: KO[k] for k in SIX}, "달": nm_months(), "차수": rounds(), "길": van, "날": day, "위험": risk, "성적": rec(f[["target", "item", "고른 것", "r14", "r12", "r13", "r9", "now", "gain_pct", "p", "p_holm", "방향", "판정"]]), "경보": rec(ev), "잡음": rec(rd("risk14_noise")), "단계": rec(rd("risk14_stage"), 3), "사건": e, "포함": rec(cov, 1), "실전": lv, "채점": {"공식(순수 미래)": 0, "잠정(순수 미래)": 156, "되짚기": 83, "일부 관측": 14}}


def replay() -> dict:
    m = monthly()
    m = m[m.m >= "2016-01"]
    mon = sorted(m.m.unique())
    P = {i: {c: num(g.set_index("m").p.reindex(mon), 3) for c, g in q.groupby("country")} for i, q in m.groupby("i")}
    nm = nm_months()
    # 전문가 무게(13차의 계속 배우는 결합)와 배운 것
    wt = pd.read_parquet(W / "r13/weights_NM.parquet")
    wt["item"] = wt["item"].astype(str)
    if "goal" not in wt:
        wt["goal"] = (pd.to_datetime(wt.date).dt.to_period("M") + 1).astype(str)
    ws = {}
    for i, g in wt[wt.goal >= "2018-01"].groupby("item"):
        g = g.drop_duplicates("goal").set_index("goal").drop(columns=["item", "date"], errors="ignore").apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        ws[i] = {k: {EX.get(c, c): round(float(x), 3) for c, x in r.dropna().items() if abs(x) >= 0.01} for k, r in g.iterrows()}
    ev = pd.read_parquet(OUT / "events14.parquet")
    q = ev[ev.출처.str.contains("GHCN") & (ev.공개일 >= "2018-01-01") & ev.품목.isin(["onion", "garlic", "apple", "pear", "potato"])]
    wx = [{"달": a, "나라": b, "종류": c, "품목": sorted(set(x.품목))} for (a, b, c), x in q.groupby([q.공개일.dt.strftime("%Y-%m"), "나라", "종류"])]
    return {"ko": {k: KO[k] for k in SIX}, "묶": {"onion": "onion", "clove": "garlic", "apple": "apple", "pear": "pear", "beef": "beef", "pork": "pork"}, "월": mon, "지수": P, "달": nm, "무게": ws, "사건": [x for x in events() if x["공개"] >= "2015-01-01"], "기상": wx, "나라": {k: v["이름"] for k, v in json.load(open(OUT / "atlas14.json"))["나라"].items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("global", "forecast", "replay"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = {"global": world, "forecast": forecast, "replay": replay}[a.what]()
    j = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/").replace("NaN", "null")
    t = (HERE / f"html/{a.what}.html").read_text(encoding="utf8")
    t = t.replace("/*CSS*/", (HERE / "html/base.css").read_text(encoding="utf8")).replace("/*LIB*/", (HERE / "html/lib.js").read_text(encoding="utf8"))
    open(a.out, "w", encoding="utf8").write(t.replace("/*DATA*/null", j))
    print(a.what, round(len(j) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
