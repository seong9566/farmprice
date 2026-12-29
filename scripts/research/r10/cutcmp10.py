"""10차 부위별 비교: 9차 avg9를 '말일에 이번 달 평균을 안다'(9차 보고)와 '모른다'(실제 공개 조건) 두 가지로 다시 계산해 cut10과 같은 줄에서 견준다. 전가 속도, 비대칭, 앞서 가는 부위도 여기서 낸다.

    python scripts/research/r10/cutcmp10.py --w <작업 폴더> --data-dir <저장소 data 또는 원자료>    # cutcmp10.csv, cut_pass10.csv, cut_lead10.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import cut10 as K
import cuts9 as R9
from score7 import block_ci, block_p

HEAD = ("2022-01", "2026-11")


def avg9(month: pd.DataFrame, car: pd.Series, day: pd.DataFrame, base: int, extra: int = 0) -> pd.DataFrame:
    """base 31: 이번 달 값을 안다(9차 말일). 30: 말일이지만 모른다. 23: 23일. extra=1이면 아직 정답이 없는 다음 달까지 낸다(실전 기록용)."""
    a = np.log(np.exp(car).groupby(car.index.to_period("M")).mean())
    out = []
    for part in month:
        p = month[part].dropna()
        if extra:
            end = car.index[-1].to_period("M")
            for q in (end, end + 1):
                if q not in p.index:
                    p.loc[q] = p.iloc[-1]  # 자리만 채움. 정답 칸은 쓰지 않는다
            p = p.sort_index()
        old = R9.FIRST
        R9.FIRST = pd.Period("2021-07", "M")
        try:
            q = R9.wholesale(p, a, day, base)
        finally:
            R9.FIRST = old
        out.append(q.assign(part=part, base=base))
    return pd.concat(out, ignore_index=True)


def compare(r: pd.DataFrame, month: pd.DataFrame, car: pd.Series, day: pd.DataFrame) -> pd.DataFrame:
    got = {}
    for name, base in (("avg9_knows_month", 31), ("avg9_eom", 30), ("avg9_23", 23)):
        q = avg9(month, car, day, base)
        got[name] = q.set_index(["part", "target"])[["avg9", "actual"]]
    rows, kept = [], []
    for vname, b, rival in (("23일", 23, "avg9_23"), ("말일", 31, "avg9_eom")):
        q = K.view(r[r.target == "m1"], b).set_index(["part", "goal"])
        q = q[["date", "last", "season", "mix", "ecm", "c10", "actual"]].copy()
        q["avg9"] = got[rival].avg9.reindex(q.index)
        q["avg9_knows_month"] = got["avg9_knows_month"].avg9.reindex(q.index)
        q["c10_avg9"] = q[["c10", "avg9"]].mean(axis=1)
        q = q.dropna(subset=["actual", "avg9", "c10"]).reset_index()
        q = q[(q.goal >= HEAD[0]) & (q.goal <= HEAD[1])]
        kept.append(q.assign(view=vname))
        for name, g in [("5부위 평균", q[q.part.isin(K.FIVE)]), ("10부위 평균", q), *q.groupby("part")]:
            e = {c: np.abs(np.expm1(g[c] - g.actual)).to_numpy() * 100 for c in ("last", "season", "mix", "ecm", "avg9", "avg9_knows_month", "c10", "c10_avg9")}
            row = {"view": vname, "part": name, "n": len(g), "months": g.goal.nunique(), **{c: v.mean() for c, v in e.items()}}
            for c in ("c10", "c10_avg9"):
                lo, hi = block_ci(g.goal.to_numpy(), e[c] - e["avg9"])
                won = pd.Series(e[c] - e["avg9"]).groupby(g.goal.str[:4].to_numpy()).mean() < 0
                row |= {f"{c}_ci_low": lo, f"{c}_ci_high": hi, f"{c}_p": block_p(g.goal.to_numpy(), e[c] - e["avg9"]), f"{c}_years": f"{won.sum()}/{len(won)}"}
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(kept)


def passing(week: pd.DataFrame, car: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """주별로: 경락가가 움직인 뒤 0~8주 동안 부위 가격에 반영된 몫(오를 때와 내릴 때 따로), 부위끼리의 앞섬. 서술이며 예측 성적이 아니다."""
    cw = np.log(np.exp(car).groupby((car.index - pd.to_timedelta(car.index.day_of_week, unit="D")).normalize()).mean()).reindex(week.index)
    dc = cw.diff()
    rows = []
    for part in week:
        w = week[part]
        for side, x in (("전체", dc), ("오를 때", dc.clip(lower=0)), ("내릴 때", dc.clip(upper=0))):
            lags = pd.concat({k: x.shift(k) for k in range(9)}, axis=1)
            if side != "전체":
                other = (dc - x)
                lags = pd.concat([lags, pd.concat({f"o{k}": other.shift(k) for k in range(9)}, axis=1)], axis=1)
            z = lags.assign(y=w.diff()).dropna()
            if len(z) < 80:
                continue
            X = np.column_stack([np.ones(len(z)), z.drop(columns="y").to_numpy()])
            b = np.linalg.solve(X.T @ X + 1e-4 * np.eye(X.shape[1]), X.T @ z.y.to_numpy())[1:10]
            c = np.cumsum(b)
            rows.append({"part": part, "side": side, "weeks": len(z), **{f"after_{k}w": c[k] for k in (0, 1, 2, 4, 8)}})
    lead = []
    d = week.diff()
    for a in week:
        for b in week:
            if a != b:
                q = pd.concat([d[a], d[b].shift(-1), d[b], dc, dc.shift(-1)], axis=1).dropna()
                q.columns = ["a", "b1", "b", "c", "c1"]
                X = np.column_stack([np.ones(len(q)), q[["a", "b", "c", "c1"]].to_numpy()])
                beta, *_ = np.linalg.lstsq(X, q.b1.to_numpy(), rcond=None)
                res = q.b1.to_numpy() - X @ beta
                se = np.sqrt(res.var(ddof=X.shape[1]) * np.linalg.inv(X.T @ X)[1, 1])
                lead.append({"from": a, "to": b, "weeks": len(q), "effect": beta[1], "t": beta[1] / se})
    return pd.DataFrame(rows), pd.DataFrame(lead)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    a = ap.parse_args()
    out = a.w / "r10"
    week, month = K.load(out / "parts.csv")
    s = pd.read_parquet(a.w / "base/series8.parquet")
    car = s[s.key == "pork"].set_index("date").x.sort_index()
    fc = K.carcass_fc(out, "pork")
    r = pd.read_parquet(out / "cut10_2026-11.parquet")
    t, kept = compare(r, month, car, fc[["m0", "m1"]])
    t.round(4).to_csv(out / "cutcmp10.csv", index=False)
    kept.to_parquet(out / "cutcmp10_pred.parquet")
    p, l = passing(week, car)
    p.round(4).to_csv(out / "cut_pass10.csv", index=False)
    l.round(4).to_csv(out / "cut_lead10.csv", index=False)
    print(t[["view", "part", "n", "last", "season", "avg9_knows_month", "avg9", "ecm", "c10", "c10_avg9", "c10_ci_low", "c10_ci_high", "c10_p", "c10_years", "c10_avg9_ci_low", "c10_avg9_ci_high"]].round(2).to_string())
    print(p.round(2).to_string())
    print(l[l.t.abs() > 3].sort_values("t", ascending=False).round(2).head(15).to_string())
