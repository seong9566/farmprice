"""기존 여섯 품목: final10이 지금 운영 예측보다 나은가(사후 비교. 운영 예측은 정답을 본 뒤 고른 것이 아니다).

    python scripts/research/r10/vsops10.py --w <작업 폴더>    # vs_ops10.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import score10 as C

ap = argparse.ArgumentParser()
ap.add_argument("--w", type=Path, required=True)
w = ap.parse_args().w
d, ch = pd.read_parquet(w / "r10/old10_pred.parquet"), pd.read_csv(HERE / "choice10.csv")
ch = ch[ch.space == "old"].set_index(["key", "target"]).final
d = d[d.period == "head"]
rows = []
for (item, t), g in d.groupby(["item", "name"]):
    if t not in ("D7", "D30", "NM", "M3", "M6"):
        continue
    f = ch.get((item, t), ("g10" if item in ("beef", "pork") else "c10") if t[0] == "D" else "o10")  # 개발 기간 표본이 없는 줄은 계획의 기본값
    g = g.assign(day=pd.to_datetime(g.date).dt.day)
    g = (g[g.on == 23] if "on" in g else g) if t == "NM" else g
    g = g.dropna(subset=["actual", "base", f])
    a, b = (np.abs(np.exp(g[c] - g.actual) - 1).to_numpy() * 100 for c in (f, "base"))
    lo, hi = C.S.block_ci(g.block.to_numpy(), a - b) if hasattr(C.S, "block_ci") else C.block_ci(g.block.to_numpy(), a - b)
    year = pd.DataFrame({"y": g.block.str[:4], "d": a - b}).groupby("y").d.mean()
    rows.append({"item": item, "target": t, "n": len(g), "final": f, "oper_mape": b.mean(), "final_mape": a.mean(), "gain_pct": (1 - a.mean() / b.mean()) * 100, "ci_low": lo, "ci_high": hi, "p": C.S.block_p(g.block.to_numpy(), a - b) if hasattr(C.S, "block_p") else np.nan, "years_won": f"{(year < 0).sum()}/{len(year)}"})
r = pd.DataFrame(rows)
r["holm_p"] = r.index.map(C.S.holm(r.p.to_dict()))
r.round(4).to_csv(w / "r10/vs_ops10.csv", index=False)
o = pd.read_csv(w / "r10/head10_old.csv")
o = o[o["view"] == o.target.map(lambda t: "d23" if t == "NM" else "all")].set_index(["item", "target"]).final_mape
assert np.allclose(o.reindex(pd.MultiIndex.from_frame(r[["item", "target"]])).to_numpy(), r.final_mape, atol=1e-3), "본 표와 다르다"
print(r.round(3).to_string())
