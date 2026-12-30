"""화면용 가상 거래소 자료를 만들어 HTML 한 파일에 넣는다.

    <numba 환경>/bin/python scripts/research/r12/viz12.py --out <폴더>     # FARMPRICE_R12_VIRTUAL_MARKET.html

market12의 실제 계산 결과를 그대로 싣는다(화면이 값을 새로 만들지 않는다). 가격은 평년 = 100인 지수. 원자료 값은 싣지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import market12 as K
import numpy as np
import pandas as pd
from common12 import HERE, OUT, W
from marketuse12 import PARAMS, start
from scenario12 import N, W0, shocks

SHOW = ["price", "volume", "ask_unfilled", "bid_unfilled", "retail_unfilled", "consumer_short", "eaten", "retail_price", "import_order", "import_arrive", "farm_stock", "store_stock", "trade_stock", "waste", "expect", "gov_sold", "deal_failed"]
RUNS = 3


def first(item: str):
    """scenario12와 같은 출발 상태."""
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet", columns=["date", "x", "key"])
    f = pd.read_parquet(OUT / "frame10.parquet", columns=["key", "date", "now"])
    x = pd.concat([s[s.key == item].set_index("date").x, f[f.key == item].set_index("date").now]).sort_index()
    x = x[~x.index.duplicated(keep="last")]
    x = x.reindex(pd.date_range(x.index[0], x.index[-1])).ffill(limit=10).rolling(7, min_periods=2).mean()
    nm = pd.concat([x.shift(364 * j) for j in range(1, 6)], axis=1).mean(axis=1)
    dev = (x - nm).reindex(x.index[-1] - pd.to_timedelta(np.arange(8, -1, -1) * 7, "D")).ffill().fillna(0).to_numpy()
    h = pd.read_parquet(W / f"r11/head_{item}.parquet").sort_values("origin").iloc[-1]
    return dev, float(np.exp(np.clip(h.stock_dev, -0.6, 0.6)))


def pack(r: dict, book: bool) -> dict:
    o = {c: np.round(r["out"][:, K.COL.index(c)] * (100 if c in ("price", "retail_price", "expect") else 1), 1 if "price" in c or c == "expect" else 3).tolist() for c in SHOW}
    if book:
        b, kd = r["book"], K.KIND
        o["side"] = [[[round(float(b[t, kd == k, j].sum()), 3) for j in (1, 2, 4, 5)] for k in range(6)] for t in range(N)]
        cur = []
        for t in range(N):
            c = []
            for p, q, sg in ((0, 1, 1), (3, 4, -1)):
                ok = b[t, :, q] > 1e-9
                i = np.argsort(sg * b[t, ok, p])
                pr, cu = b[t, ok, p][i], np.cumsum(b[t, ok, q][i])
                pick = np.unique(np.linspace(0, len(pr) - 1, min(len(pr), 12)).astype(int)) if len(pr) else []
                c.append([[round(float(pr[j]) * 100, 1), round(float(cu[j]), 3)] for j in pick])
            cur.append(c)
        o["curve"] = cur
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    ten = pd.read_csv(OUT / "market12_ten.csv")
    sc = pd.read_csv(OUT / "scenario12.csv")
    d = {"weeks": N, "start": "2026-12-28", "items": {}}
    for item, ko in (("onion", "양파"), ("pork", "돼지")):
        dev, mul = first(item)
        S = {"그대로(충격 없음)": ({}, None, "비교 기준"), **shocks(item)}
        Z, err = {}, 0.0
        for n, (kw, _, basis) in S.items():
            runs = []
            for sd in range(RUNS):
                st, ws = start(item, sd, W0, dev, mul)
                r = K.run(PARAMS[item], N, 800 + sd, W0, st, ws, keep=sd == 0, **kw)
                err = max(err, r["goods_error"], r["money_error"])
                runs.append(pack(r, sd == 0))
            q = sc[(sc["item"] == ko) & (sc.scenario == n)]
            Z[n] = {"basis": basis, "runs": runs, "stat": None if q.empty else {k: (None if pd.isna(v) else round(float(v), 1)) for k, v in q.iloc[0][["peak_change_pct", "low", "high", "peak_week", "onset_week", "normal_week", "past_elastic_pct"]].items()}}
        t = ten[ten["item"].str.contains(ko)]
        d["items"][ko] = {"scen": Z, "err": err, "ten": [[r.phenomenon, round(float(r.seeds_ok_pct)), str(r[-1]) == "True"] for r in t.itertuples()]}
        print(ko, len(Z), "보존 오차", err)
    html = (HERE / "viz12.html").read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "FARMPRICE_R12_VIRTUAL_MARKET.html").write_text(html, encoding="utf8")
    print(len(html) / 1e6, "MB")


if __name__ == "__main__":
    main()
