"""품목별 전문 모델 고르기(계획 2절). 2019~2021에서 12차보다 2% 넘게 나은 후보가 있을 때만 바꾼다.

    python final14.py dev      # pick14.csv, frozen14.json의 final
    python final14.py head     # final14_<목표>.parquet, final14.csv, final14_year.csv
"""

import json
import sys

import numpy as np
import pandas as pd
from common14 import A2, C, OUT, SIX, W, ape, full, holm, judge, log, state, without_top2
from transfer14 import FZ

NAMES = ("D1", "D3", "D7", "D14", "D30", "A7", "A30", "NM", "M3", "M6")
CAND = {"13차": "r13", "계속 배우는 결합": "S", "9차": "r9", "해외 경험": "T14", "실패 예상 결합": "F14"}
LONG = {"M3": 6, "M6": 6}


def frame(name: str) -> pd.DataFrame:
    d = pd.read_parquet(W / f"r13/final_{name}.parquet")
    d["item"], d["date"] = d["item"].astype(str), pd.to_datetime(d.date)
    if name in ("NM", "M3", "M6"):
        t = pd.read_parquet(OUT / f"tr_{dict(NM=1, M3=3, M6=6)[name]}.parquet")
        t = t[~t["item"].isin(["apple", "pear"])].assign(item=lambda x: x["item"].replace({"apple_rep": "apple", "pear_rep": "pear"}))
        d = d.merge(t.rename(columns={"P|tree|전이 셋": "T14"})[["item", "goal", "T14"]], on=["item", "goal"], how="left")
        d["T14"] = d.T14.fillna(d.r12)
    if name in ("NM", "M3") and (OUT / f"failall_{name}.parquet").exists():
        f = pd.read_parquet(OUT / f"failall_{name}.parquet")[["item", "goal", "자신 없으면 12차"]].rename(columns={"자신 없으면 12차": "F14"})
        d = d.merge(f, on=["item", "goal"], how="left")
        d["F14"] = d.F14.fillna(d.r12)
    return d


def dev() -> None:
    out = []
    for n in NAMES:
        d = frame(n)
        for i in SIX:
            g = d[(d["item"] == i) & d.goal.between(*A2) & d.actual.notna() & d.r12.notna()]
            e = {k: ape(g[c].fillna(g.r12), g.actual).mean() for k, c in CAND.items() if c in g}
            b = ape(g.r12, g.actual).mean()
            k = min(e, key=e.get)
            out.append({"target": n, "item": i, "12차": b, **e, "pick": k if e[k] < 0.98 * b else "12차"})
            for q, v in e.items():
                log("최종 고르기", f"{n} {i} {q}", "A2", "MAPE", v)
    r = pd.DataFrame(out)
    r.to_csv(OUT / "pick14.csv", index=False)
    z = json.load(open(FZ))
    z["final"] = {f"{x.target}|{x.item}": x.pick for x in r.itertuples()}
    json.dump(z, open(FZ, "w"), ensure_ascii=False, indent=1)
    print(r.round(2).to_string())


def head() -> None:
    pick, R, Y = json.load(open(FZ))["final"], [], []
    for n in NAMES:
        d, parts = frame(n), []
        for i in SIX:
            g = d[(d["item"] == i)].copy()
            k = pick[f"{n}|{i}"]
            g["r14"], g["pick14"] = g[CAND[k]].fillna(g.r12) if k != "12차" else g.r12, k
            parts.append(g)
            v = g[g.goal.between(*C) & g.actual.notna() & g.r12.notna()]
            j = judge(v.r14, v.r12, v.actual, v.goal, LONG.get(n, 1))
            m = full(v.r14, v.actual, v.now)
            R.append({"target": n, "item": i, "고른 것": k, "r14": j["cand"], "r12": j["ref"], "r13": ape(v.r13, v.actual).mean(), "r9": ape(v.r9, v.actual).mean() if "r9" in v else np.nan, "now": np.nanmean(ape(v.now, v.actual)), **{q: w for q, w in j.items() if q not in ("cand", "ref")}, "두달빼고": without_top2(v.r14, v.r12, v.actual, v.goal), "방향": m["direction"], "중앙값": m["median"], "p90": m["p90"], "편향": m["bias"], "방향12": full(v.r12, v.actual, v.now)["direction"]})
            for y, q in v.groupby(v.goal.str[:4]):
                Y.append({"target": n, "item": i, "year": y, "n": len(q), "r14": ape(q.r14, q.actual).mean(), "r12": ape(q.r12, q.actual).mean(), "r13": ape(q.r13, q.actual).mean()})
        pd.concat(parts).to_parquet(OUT / f"final14_{n}.parquet")
    r = pd.DataFrame(R)
    i = r["고른 것"] != "12차"
    r["p_holm"] = np.nan
    r.loc[i, "p_holm"] = holm(r.p[i])
    r["판정"] = [state(x, x["p_holm"], x["두달빼고"]) if x["고른 것"] != "12차" else "12차 유지" for x in r.to_dict("records")]
    r.to_csv(OUT / "final14.csv", index=False)
    pd.DataFrame(Y).to_csv(OUT / "final14_year.csv", index=False)
    print(r[["target", "item", "고른 것", "r14", "r12", "r13", "r9", "gain_pct", "p", "p_holm", "두달빼고", "years_won", "방향", "판정"]].round(3).to_string())


if __name__ == "__main__":
    {"dev": dev, "head": head}[sys.argv[1]]()
