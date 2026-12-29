"""10차 가설 표: H1~H6의 판정과 Holm 보정을 한 파일로, 80% 범위를 9차와 같은 줄에서 비교.

    python scripts/research/r10/hypo10.py --w <작업 폴더>     # hypo10.csv, hypo10_sum.csv, range_vs9.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import score10 as S10
from unc7 import interval_score

MAIN = ["D7", "D30", "M3", "M6"]


def holm(p: pd.Series) -> pd.Series:
    return p.index.map(S10.S.holm(p.dropna().to_dict())).to_series(index=p.index)


def verdict(d: pd.DataFrame) -> pd.Series:
    """계획의 '확인'에 Holm p < 0.05까지 더한 것만 '확인', 나머지 '확인' 칸은 '구간만 통과'."""
    return d.decision.where(d.decision != "CONFIRMED", d.holm_p.lt(0.05).map({True: "확인", False: "구간만 통과"})).replace({"WORSE": "나쁨", "BETTER": "나음(불확실)", "TIE": "비김"})


def main(w: Path) -> dict[str, pd.DataFrame]:
    r, rows = w / "r10", []
    pick = lambda t: t[((t["view"] == "all") & t.target.isin(MAIN)) | ((t["view"] == "d23") & (t.target == "NM"))]
    for name, f, idc in (("H1 기존 품목", "head10_old", "item"), ("H2 신규·품종", "head10_pool", "key")):
        t = pd.read_csv(r / f"{f}.csv").rename(columns={idc: "series"})
        if idc == "item":  # 통마늘(난지 대서)은 기존 표에 없어 신규 표의 줄을 쓴다
            b = pd.read_csv(r / "head10_pool.csv").query("key == 'bulb_daeseo'").rename(columns={"key": "series"})
            t = pd.concat([t, b], ignore_index=True)
        t = pick(t if idc == "item" else t[t.kind != "old"]).reset_index(drop=True)
        rows.append(t.assign(hypothesis=name, base=t.best9_mape, new=t.final_mape, holm_p=holm(t.p))[["hypothesis", "series", "target", "n", "blocks", "base", "new", "ci_low", "ci_high", "p", "holm_p", "decision"]])
    c = pd.read_csv(r / "cutcmp10.csv")
    c = c[c.part.str.startswith("5부위")].reset_index(drop=True)
    rows.append(pd.DataFrame({"hypothesis": "H3 돼지 다섯 부위 다음 달", "series": c.part, "target": c["view"], "n": c.n, "blocks": c.months, "base": c.avg9, "new": c.c10, "ci_low": c.c10_ci_low, "ci_high": c.c10_ci_high, "p": c.c10_p, "holm_p": holm(c.c10_p), "decision": ["CONFIRMED" if hi < 0 else "BETTER" for hi in c.c10_ci_high]}))
    s = pd.read_csv(r / "head10_stale.csv")
    s = s[(s.horizon == "D30") & s.gap_days.between(1, 6)].groupby("key").agg(n=("n", "sum"), base=("cap9", "mean"), new=("interp10", "mean")).reset_index()
    rows.append(s.rename(columns={"key": "series"}).assign(hypothesis="H4 묵은 자료(30일 뒤, 1~6일 묵음)", target="D30", ci_low=np.nan, ci_high=np.nan, p=np.nan, holm_p=np.nan, decision=["BETTER" if n < 0.99 * b else "WORSE" if n > 1.01 * b else "TIE" for n, b in zip(s.new, s.base)]))  # 묵은 날수마다의 구간은 head10_stale.csv
    h6 = pd.read_csv(r / "demand_value.csv")
    h6 = h6.assign(series=lambda d: d.key + " + " + d.source, base=lambda d: d.without, new=lambda d: d["with"])
    m = pd.read_csv(r / "market_value.csv")
    m = m[m.key == "전체"]
    for k in ("garak_only", "six_markets"):
        h6 = pd.concat([h6, pd.DataFrame({"source": k, "series": f"26개 줄 + {k}", "target": m.target, "n": m.n, "base": m.c10, "new": m[k], "ci_low": m[f"{k}_ci_low"], "ci_high": m[f"{k}_ci_high"], "p": m[f"{k}_p"]})], ignore_index=True)
    h6["holm_p"] = pd.concat([holm(g.p) for _, g in h6.groupby("source")]).reindex(h6.index)
    h6["decision"] = ["CONFIRMED" if hi < 0 else "WORSE" if lo > 0 else "TIE" for lo, hi in zip(h6.ci_low, h6.ci_high)]
    rows.append(h6.assign(hypothesis="H6 " + h6.source.isin(["garak_only", "six_markets"]).map({True: "전국 물량", False: "수요 자료"}))[["hypothesis", "series", "target", "n", "base", "new", "ci_low", "ci_high", "p", "holm_p", "decision"]])
    h = pd.concat(rows, ignore_index=True)
    h["verdict"] = verdict(h)

    b = pd.read_parquet(r / "bands10.parquet", columns=["key", "date", "target", "y", "block", "space", "lo80", "hi80"]).query("space == 'pool'")
    q = pd.read_parquet(w / "r9/range9.parquet", columns=["key", "date", "target", "lo80", "hi80"])
    q["target"] = q.target.map(S10.NAME)
    z = b.merge(q, on=["key", "date", "target"], suffixes=("", "_9")).dropna(subset=["y", "lo80", "hi80", "lo80_9", "hi80_9"])
    z = z[(z.block >= "2022-01") & (z.block <= "2026-11")]
    for n in ("", "_9"):
        z[f"in{n}"], z[f"score{n}"] = z.y.between(z[f"lo80{n}"], z[f"hi80{n}"]) * 100.0, interval_score(z[f"lo80{n}"], z[f"hi80{n}"], z.y, 0.2)
    v = z.groupby(["key", "target"]).agg(n=("y", "size"), months=("block", "nunique"), cover10=("in", "mean"), cover9=("in_9", "mean"), score10=("score", "mean"), score9=("score_9", "mean")).reset_index()
    v = v[v.months >= 12]
    v["ratio"] = v.score10 / v.score9
    out = {"hypo10": h, "range_vs9": v}
    ok = lambda c: v[c].between(75, 85).mean() * 100
    extra = pd.DataFrame([{"hypothesis": "H5 80% 범위", "칸": len(v), "75~85% 칸(10차,%)": ok("cover10"), "75~85% 칸(9차,%)": ok("cover9"), "구간 점수 비(평균)": v.ratio.mean()}])
    out["hypo10_sum"] = pd.concat([h.groupby("hypothesis").verdict.value_counts().unstack(fill_value=0).assign(칸=lambda d: d.sum(axis=1)).reset_index(), extra], ignore_index=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    a = ap.parse_args()
    o = main(a.w)
    for n in ("hypo10", "range_vs9", "hypo10_sum"):
        o[n].round(4).to_csv(a.w / f"r10/{n}.csv", index=False)
    print(o["hypo10_sum"].round(2).to_string())
    print(o["hypo10"][o["hypo10"].verdict.isin(["확인", "구간만 통과"])].round(3).to_string())
