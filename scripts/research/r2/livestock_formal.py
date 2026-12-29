"""묶음 F 정식 시험: 일별 경락가로 한우(거세)·돼지(탕박)의 단기 예측을 채점한다. 계획은 00의 덧붙임 8(한우), 9(돼지).

    python scripts/research/r2/livestock_formal.py --data-dir data --monthly livestock_monthly_predictions.csv --items beef --out data/processed/research-r2

특징, 벌점, 자료 읽기, 소량 거래일 규칙은 3차 livestock_r3.py를 고치지 않고 쓴다. 최근 구간은 raw/ekape_auction_recent에 있다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r3"))
import judge3 as J3  # noqa: E402
import livestock_r3 as L3  # noqa: E402

from farmprice.model import livestock as ls  # noqa: E402

FROM = {"beef": "2023-04-01", "pork": "2019-10-01"}  # 특징에 앞 석 달이 필요하다
YEARS = {"beef": (2023, 2026), "pork": (2019, 2026)}
UNSEEN = {"beef": (2023, 2025), "pork": (2019, 2024)}  # 그 뒤는 3차가 이미 채점했다
MAIN, SIMPLE = "ridge_heads", "ma30_half"
KEEP = {"beef": ("d14", "d30", "avg30", "next_month"), "pork": ("d14", "avg30")}  # 통과해 실전 기록을 남기는 대상
BASES = ("B0_last", "B1_ma7", "B5_oper")


def decide(g: pd.DataFrame, target: str, item: str) -> pd.DataFrame:
    """기준 셋을 모두 이기고, 단순한 방법보다 나쁘지 않고, 처음 보는 해에도 나아야 통과."""
    rows = [J3.evaluate(g, L3.DAYS[target], [MAIN], b, MAIN, select=None, confirm=YEARS[item], floor=SIMPLE) for b in BASES]
    t = pd.concat(rows, ignore_index=True)
    new = g[g.date.dt.year.between(*UNSEEN[item])].dropna(subset=["actual", MAIN, *BASES])
    t["unseen_base"] = [J3.ape(new[b], new.actual).mean() for b in BASES]
    t["unseen"] = J3.ape(new[MAIN], new.actual).mean()
    ok = (t.decision == "BACKTEST_PASSED").all() and (t.unseen < t.unseen_base).all()
    hold = t.meets.all() and (t.unseen < t.unseen_base).all() and not (t.decision == "REJECTED").any()
    return t.assign(item=item, target=target, final="PASS" if ok else "HOLD" if hold else "REJECT")


def shadow(p: pd.DataFrame, item: str, path: Path) -> None:
    """마지막 경매일에서 내다본 값(원/kg)을 덧붙인다. 이미 적은 예측은 고치지 않는다."""
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = {(r["item"], r["origin"], r["target"]) for r in map(json.loads, old)}
    last = p[(p.date == p.date.max()) & p.target.isin(KEEP[item])]
    new = [{"item": item, "origin": str(r.date.date()), "target": r.target, "model": MAIN, "predicted": round(np.exp(getattr(r, MAIN))),
            "now": round(np.exp(r.B0_last)), "ma7": round(np.exp(r.B1_ma7))} for r in last.itertuples()]
    new = [r for r in new if (r["item"], r["origin"], r["target"]) not in done]
    path.write_text("".join(x + "\n" for x in [*old, *(json.dumps(r, ensure_ascii=False) for r in new)]), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--monthly", type=Path, required=True, help="운영 월 예측을 원점마다 다시 만든 3차 결과")
    parser.add_argument("--items", nargs="+", choices=list(FROM), default=["beef"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shadow", type=Path, help="통과한 대상의 새 예측을 덧붙일 폴더")
    args = parser.parse_args()
    panel, op = ls.build_panel(args.data_dir), pd.read_csv(args.monthly)
    preds, judged = [], []
    for item in args.items:
        old = L3.series(L3.raw(args.data_dir / "raw/ekape_auction" / item), item)
        new = L3.series(L3.raw(args.data_dir / "raw/ekape_auction_recent" / item), item)
        print(item, len(new), "일, 소량 거래로 뺀 날", int(new.dropped_small.iloc[0]))
        o = op[op.series == item]
        oper = {(pd.Period(a, "M"), pd.Period(b, "M")): np.log(v) for a, b, v in zip(o.last_observation_month, o.target_month, o.predicted)}
        with mock.patch.dict(L3.SCORE_FROM, FROM), mock.patch.dict(L3.SETS, {k: L3.SETS[k] for k in ("ridge", MAIN)}, clear=True):
            p = L3.run(old, new, None, item)
        base = L3.baselines(new, ls.log_prices(panel, item, "wholesale"), oper, item, pd.DatetimeIndex(p.date.unique()), with_ai=False)
        done = []
        for target, g in p.groupby("target", sort=False):
            g = g.join(base[target], on="date").assign(goal=lambda x, t=target: (x.date + pd.Timedelta(days=L3.DAYS[t])).dt.to_period("M").astype(str))
            g[SIMPLE] = g.B2_ma30 + (g.B4_season - g.B0_last) / 2
            done.append(g)
            judged.append(decide(g, target, item))
        preds.append(pd.concat(done))
        if args.shadow:
            shadow(preds[-1], item, args.shadow / f"{item}_daily.jsonl")
    j = pd.concat(judged, ignore_index=True)
    for p in preds:
        item = p["item"].iloc[0]
        name = "livestock_formal" if item == "beef" else f"livestock_formal_{item}"  # 품목마다 파일을 나눠 다른 품목의 기록을 건드리지 않는다
        p.to_parquet(args.out / f"{name}.parquet", index=False)
        j[j["item"] == item].to_csv(args.out / f"{name}.csv", index=False)
    print(j[["item", "target", "base", "confirm_base", "confirm", "relative_gain", "better_years", "tail_change", "ci_high", "floor_mape",
             "unseen_base", "unseen", "n", "windows", "final", "why"]].round(3).to_string())


if __name__ == "__main__":
    main()
