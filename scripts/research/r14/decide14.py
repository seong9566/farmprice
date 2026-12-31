"""가설마다의 정식 판정과 목표 점검, 독립 감사에서 나온 추가 확인(사후). 모델을 새로 배우지 않고 저장한 예측만 읽는다.

    python decide14.py h1 | h2 | h3 | noise | null | goals
"""

import json
import sys

import numpy as np
import pandas as pd
from common14 import C, OUT, SIX, W, ape, boot, holm, judge, state, without_top2

SIXR = {"onion": "양파", "clove": "깐마늘", "apple_rep": "사과", "pear_rep": "배", "beef": "한우", "pork": "돼지"}


def uniq(o: pd.DataFrame) -> pd.DataFrame:
    """정답이 똑같은 가격 줄(품종 하나뿐인 품목의 대표와 합)은 하나만 센다."""
    P = o.pivot_table(index="goal", columns="item", values="actual")
    c, drop = list(P.columns), set()
    for i, a in enumerate(c):
        for b in c[i + 1:]:
            q = (P[a] - P[b]).dropna()
            if len(q) > 12 and (q.abs() < 1e-6).mean() > 0.9:
                drop.add(a if b in SIXR else b)
    return o[~o["item"].isin(drop)]


def versus(o: pd.DataFrame, pairs: list[tuple], long: int, tag: dict) -> list[dict]:
    rows = []
    for new, ref in pairs:
        v = o[o.goal.between(*C) & o.actual.notna() & o[new].notna() & o[ref].notna()]
        j = judge(v[new], v[ref], v.actual, v.goal, long)
        e = pd.DataFrame({"item": v["item"], "a": ape(v[new], v.actual), "b": ape(v[ref], v.actual)}).groupby("item").mean()
        u = uniq(v)
        rows.append({**tag, "모델": new.split("|", 1)[-1], "견줌": ref.split("|", 1)[-1], **j, "가격 수": len(e), "두 달 빼고": without_top2(v[new], v[ref], v.actual, v.goal), "나빠진 가격(%)": (e.a > e.b).mean() * 100, "5% 넘게 나빠진 가격": int((e.a > 1.05 * e.b).sum()), "겹친 줄 뺀 이득(%)": float((1 - ape(u[new], u.actual).mean() / ape(u[ref], u.actual).mean()) * 100), "여섯 품목 이득(%)": float((1 - e.a.reindex(SIXR).mean() / e.b.reindex(SIXR).mean()) * 100), **{f"{n} 이득(%)": (1 - e.a[k] / e.b[k]) * 100 for k, n in SIXR.items() if k in e.index}})
    return rows


def finish(rows: list[dict], name: str) -> pd.DataFrame:
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r["판정"] = [state(x, x["p_holm"], x["두 달 빼고"]) for x in r.to_dict("records")]
    r.to_csv(OUT / f"{name}.csv", index=False)
    print(r[[c for c in r if c not in ("raw_decision",)]].round(3).to_string())
    return r


def h1() -> None:
    rows = []
    for h in (1, 3, 6, 12):
        o = pd.read_parquet(OUT / f"tr_{h}.parquet")
        P = "P|tree|"
        pairs = [(P + m, P + "한국만") for m in ("해외만", "함께", "해외 먼저", "비슷한 나라", "품목별 나라")] + [(P + "전이 셋", P + "한국만 셋"), ("P|ridge|함께", "P|ridge|한국만"), ("P|ridge|비슷한 나라", "P|ridge|한국만")]
        rows += versus(o, pairs, 1 if h == 1 else 6, {"h": h})
    finish(rows, "h1_14")


def h2() -> None:
    rows = []
    for name, f in (("NM", "fail_NM"), ("NM +해외", "fail_NM_14"), ("M3", "fail_M3")):
        o = pd.read_parquet(OUT / f"{f}.parquet")
        c = [k for k in o if k not in ("item", "date", "known", "goal", "now", "actual", "r12")]
        for m in c:
            v = o[o.goal.between(*C) & o.actual.notna() & o[m].notna() & o.r12.notna()]
            j = judge(v[m], v.r12, v.actual, v.goal, 1 if name[0] == "N" else 6)
            e = pd.DataFrame({"i": v["item"], "a": ape(v[m], v.actual), "b": ape(v.r12, v.actual), "c": ape(v["가운데 값"], v.actual)}).groupby("i").mean()
            rows.append({"목표": name, "모델": m, **j, "여섯 평균": e.a.mean(), "12차 여섯 평균": e.b.mean(), "품목 고른 이득(%)": (1 - e.a / e.b).mean() * 100, "가운데 값 대비(%)": (1 - e.a / e.c).mean() * 100, "두 달 빼고": without_top2(v[m], v.r12, v.actual, v.goal), "나아진 품목": int((e.a < e.b).sum())})
    finish(rows, "h2_14")


def h3() -> None:
    o = pd.read_parquet(OUT / "mem14.parquet")
    pairs = [(f"P|mem|{m}", "P|mem|기억 없음") for m in ("국내 사건", "해외 사건", "국내+해외 사건", "숫자만", "사건+숫자")]
    rows = versus(o, pairs, 1, {"구간": "모두"}) + versus(o[o["사건 있음"].astype(bool)], pairs, 1, {"구간": "사건이 있던 줄"}) + versus(o[o["문서 사건"].astype(bool)], pairs, 1, {"구간": "문서 사건 줄"})
    finish(rows, "h3_14")


def noise() -> None:
    """감사 지적: 한우·돼지의 하루 경매가 흔들림. 7일 평균 가격으로 사건을 다시 세고, 아무 날이나 울렸을 때의 몫과 견준다(사후)."""
    from risk14 import zigzag
    rows = []
    al = pd.read_parquet(OUT / "risk14_alarms.parquet")
    for h in (7, 14, 30):
        d = pd.read_parquet(OUT / f"risk_{h}.parquet", columns=["key", "date", "now", "thr", "tdn", "tup"])
        d = d[(d.thr == "품목별") & d.key.isin(SIX) & d.now.notna()].sort_values(["key", "date"])
        for k, g in d.groupby("key"):
            g = g.assign(s=np.log(np.exp(g.set_index("date").now).rolling("7D").mean()).to_numpy())
            day = g.date.to_numpy().astype("datetime64[D]").astype(int)
            z = (g.date >= "2021-12-31") & (g.date <= "2026-11-30")
            q = al[(al.key == k) & (al.h == h) & (al.thr == "품목별") & (al.need == 0.5)]
            for col, nm in (("now", "그날 값"), ("s", "7일 평균")):
                a, b, gd, gu = zigzag(g[col].to_numpy(), day, float(g.tdn.iloc[0]), float(g.tup.iloc[0]))
                for ev, sign, ko in ((b, 1, "오름"), (a, -1, "내림")):
                    e = day[ev]
                    nxt = lambda t: np.array([((e > x) & (e <= x + h)).any() for x in t])
                    on = q[q.dir == sign].day.to_numpy()
                    on = on[on + h <= day[-1]]
                    base = nxt(day[z.to_numpy()][:-h])
                    lo, hi = day[z.to_numpy()][[0, -1]]
                    rows.append({"h": h, "item": k, "가격": nm, "방향": ko, "문턱(%)": np.expm1(g.tup.iloc[0]) * 100, "하루 변화 표준편차(%)": g.now.diff().std() * 100, "사건": int(((e >= lo) & (e <= hi)).sum()), "경보": len(on), "맞은 몫(%)": nxt(on).mean() * 100 if len(on) else np.nan, "아무 날이나 울렸을 때(%)": base.mean() * 100})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "risk14_noise.csv", index=False)
    print(r.round(1).to_string())


def null(n: int = 300) -> None:
    """우연 효과의 두 번째 귀무: 달은 그대로 두고 벗어난 방향의 부호만 뒤집는다(감사 지적, 사후)."""
    from fail14 import load
    rng, out = np.random.default_rng(14), []
    for i, (g, cols) in load("NM").items():
        v = g[g.goal.between(*C) & g.actual.notna()]
        P, y = v[cols].to_numpy(float), v.actual.to_numpy(float)
        mid = np.nanmedian(P, axis=1)
        best = np.nanmin(ape(P, y[:, None]), axis=1).mean()
        fake = [np.nanmin(ape(mid[:, None] + (P - mid[:, None]) * rng.choice([-1, 1], (len(v), 1)), y[:, None]), axis=1).mean() for _ in range(n)]
        m = ape(mid, y).mean()
        out.append({"item": i, "가운데 값": m, "정답 보고 고른 최고": best, "부호만 뒤집은 가짜 최고": np.mean(fake), "우연 몫(%)": (m - np.mean(fake)) / (m - best) * 100})
    r = pd.DataFrame(out)
    r.to_csv(OUT / "luck_sign_NM.csv", index=False)
    print(r.round(2).to_string())


# ---------------------------------------------------------------- 목표 점검

GOAL = {"NM": {"onion": (6.0, 4.0), "clove": (1.7, 1.0), "apple": (6.5, 4.0), "pear": (6.5, 4.0), "beef": (2.3, 1.5), "pork": (3.5, 2.0)}, "D14": {"beef": (2.7,), "pork": (3.8,)}, "D30": {"beef": (2.8,), "pork": (4.8,)}, "A30": {"beef": (1.9,), "pork": (3.0,)}}
YEAR = {"onion": 17, "bulb": 8, "clove": 7, "apple": 12, "pear": 10, "beef": 5.5, "pork": 6}


def goals() -> None:
    f = pd.read_csv(OUT / "final14.csv").set_index(["target", "item"])
    old = pd.read_csv(W / "r13/goals13.csv")
    KO = {"onion": "양파", "clove": "깐마늘", "apple": "사과", "pear": "배", "beef": "한우", "pork": "돼지", "bulb": "통마늘"}
    lab = {"NM": "다음 달", "D14": "14일 뒤", "D30": "30일 뒤", "A30": "30일 평균"}
    rows = []

    def add(group, name, base, base13, now, goal, long=np.nan, note=""):
        rows.append({"묶음": group, "항목": name, "R1~R13 최우수(운영 가능한 것)": base, "R13": base13, "R14": now, "목표": goal, "장기 목표": long, "도달": bool(now <= goal), "R13 대비(%)": (1 - now / base13) * 100, "최우수 대비(%)": (1 - now / base) * 100, "비고": note})
    for t in ("NM", "D14", "D30", "A30"):
        for i in SIX:
            x = f.loc[(t, i)]
            best = min(x.r12, x.r13, x.r9 if t == "NM" else 99)
            g = GOAL[t].get(i) or (0.9 * best,)
            add("다음 달" if t == "NM" else "단기", f"{KO[i]} {lab[t]}", best, x.r13, x.r14, g[0], g[1] if len(g) > 1 else np.nan, f"고른 것: {x['고른 것']}")
    for nm, g in (("통마늘 다음 달", (3.5, 2.5)), ("돼지 부위 5종(월중) 다음 달", (2.2, 1.5)), ("돼지 부위 5종(월말) 다음 달", (1.9, 1.3))):
        x = old[old["항목"] == nm].iloc[0]
        add("다음 달", nm, min(x.기존, x["13차"]), x["13차"], x.기존, *g, "새 모델 없음, 12차까지의 방법 유지")
    an = pd.read_csv(OUT / "annual14.csv")
    an.to_string()
    for i, g in YEAR.items():
        x = old[old["항목"] == f"{KO[i]} 연간"].iloc[0]
        add("연간", f"{KO[i]} 연간", min(x.기존, x["13차"]), x["13차"], x.기존, g, note="14차 장기 모델은 비교표(annual14.csv)에만, 여기서는 기존 방법 유지")
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "goals14.csv", index=False)
    print(r.round(2).to_string(), "\n도달", int(r.도달.sum()), "/", len(r))
    print(an.round(2).to_string())


if __name__ == "__main__":
    {"h1": h1, "h2": h2, "h3": h3, "noise": noise, "null": null, "goals": goals}[sys.argv[1]]()
