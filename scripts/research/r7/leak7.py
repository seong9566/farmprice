"""누수 점검: 기준일 뒤의 자료를 지우거나 바꿔도 그날의 신호와 예측이 그대로인지 실제 자료로 확인한다.

    python scripts/research/r7/leak7.py frame --data-dir data --out out/r7     # 원자료를 기준일에서 자른 뒤 뼈대 표를 다시 만들어 견준다
    python scripts/research/r7/leak7.py model --out out/r7 --work out/leak     # 기준일 뒤에 공개되는 정답을 바꾼 뒤 모델 전체를 다시 돌려 견준다

frame: 일별 원자료(축평원·협회·aT)는 기준일까지, 공식 월 가격은 지난달까지만 남긴다. 4차 결과 파일에서 가져오는 값(운영 예측, 4차 릿지·나무·stack)은
       이미 만들어진 것이라 여기서 자를 수 없다(4차의 시험과 감사가 본 것).
model: 정답만 바꾼다. 기준 달과 그 앞 달의 예측이 하나라도 달라지면 실패다. 그 뒤 달의 예측은 달라져야 한다(시험이 실제로 무언가를 재는지 확인).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X

CUTS = ("2018-05-16", "2021-03-10", "2023-11-22", "2026-06-10")  # 품종이 바뀌는 달(사과 8~10월, 배 8월)은 자른 자료에 주 품종의 그달 값이 없어 줄이 생기지 않으므로 피한다. 그달의 첫 거래 전 날짜도 같은 까닭으로 피한다
SKIP = {"actual", "known", "r6_adapt_smooth", "r6_fixed_share", "r6_stacking", "r2_ridge_heads", "r3_ridge_heads", "r4_stack", "r4_ridge", "r4_lgbm", "r4_e", "ridge", "lgbm"}


def cut_sources(cut: pd.Timestamp) -> None:
    """원자료를 읽는 함수들을 기준일에서 자르는 것으로 바꾼다."""
    import base_monthly as B
    import daily as D
    import fetch_kmta_daily as K
    import livestock_r3 as L3
    import official as O

    for f in (X.official, X.crop_days, X.live_days, X.carried):
        f.cache_clear()
    if not hasattr(cut_sources, "real"):
        cut_sources.real = (K.load, L3.series, D.load, O.series, B.prices)
    k_load, l_series, d_load, o_series, b_prices = cut_sources.real
    K.load = lambda *a, **k: (lambda d: d[d.index <= cut])(k_load(*a, **k))
    L3.series = lambda *a, **k: (lambda d: d[d.index <= cut])(l_series(*a, **k))
    D.load = lambda *a, **k: (lambda d: d[d.index <= cut])(d_load(*a, **k))
    O.series = lambda *a, **k: {n: s[s.index <= cut] for n, s in o_series(*a, **k).items()}
    B.prices = lambda *a, **k: {n: s[s.index < cut.to_period("M")] for n, s in b_prices(*a, **k).items()}


def frame(data_dir: Path, out: Path) -> None:
    import frame7 as F

    results, rows = data_dir / "processed", []
    day, mon = pd.read_parquet(out / "day7.parquet"), pd.read_parquet(out / "mon7.parquet")
    for text in CUTS:
        cut = pd.Timestamp(text)
        cut_sources(cut)
        for item in X.DAILY:
            if item in X.LIVE:
                new = F.live_day(data_dir, item, results)
                old = day[day["item"] == item]
                cols = [c for c in new.columns if c not in SKIP and c in old]
                a, b = (t[t.date == t.date[t.date <= cut].max()].sort_values("target")[cols].reset_index(drop=True) for t in (new, old[old.date <= cut]))
                same = len(a) == len(b) and all(np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, atol=1e-10) if a[c].dtype.kind in "fbi" else (a[c].astype(str) == b[c].astype(str)).all() for c in cols)
                rows.append({"cut": text, "item": item, "table": "day7", "rows": len(a), "columns": len(cols), "same": bool(same)})
            new = F.month_frame(data_dir, results, item)
            old = mon[(mon["item"] == item)]
            cols = [c for c in new.columns if c not in SKIP and c in old]
            a, b = (t[pd.to_datetime(t.origin) == cut].sort_values("k")[cols].reset_index(drop=True) for t in (new, old))
            same = len(a) == len(b) > 0 and all(np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, atol=1e-10) if a[c].dtype.kind in "fbi" else (a[c].astype(str) == b[c].astype(str)).all() for c in cols)
            rows.append({"cut": text, "item": item, "table": "mon7", "rows": len(a), "columns": len(cols), "same": bool(same)})
            print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "leak_frame.csv", index=False)
    print(t.to_string())
    if not t.same.all():
        raise SystemExit("기준일 뒤의 자료가 신호에 들어갔습니다")


def model(out: Path, work: Path, cut: str) -> None:
    import model7 as M

    work.mkdir(parents=True, exist_ok=True)
    when = pd.Timestamp(cut)
    for name in ("day7", "mon7"):
        t = pd.read_parquet(out / f"{name}.parquet")
        late = pd.to_datetime(t.known) >= when
        t.loc[late, "actual"] = t.actual[late] + 0.7  # 기준일 뒤에 공개되는 정답을 모두 두 배로
        t.to_parquet(work / f"{name}.parquet", index=False)
    for f in out.glob("fm_*.parquet"):
        shutil.copy(f, work / f.name)
    d, _ = M.day_models(work)
    m, _ = M.mon_models(work)
    rows = []
    for name, new, key, date in (("day7_pred", d, ["item", "target", "date"], "date"), ("mon7_pred", m, ["item", "k", "origin"], "origin")):
        old = pd.read_parquet(out / f"{name}.parquet")
        j = old.merge(new, on=key, suffixes=("", "_new"))
        before = pd.to_datetime(j[date]) < when + pd.offsets.MonthBegin(1 if when.day > 1 else 0)
        for c in ("ridge", "lgbm", "ridge_e", "lgbm_e", "fm", "r7_stack", "r7_stack_nofm", "r7_served"):
            if c in j and c + "_new" in j:
                gap = (j[c] - j[c + "_new"]).abs()
                both = j[c].notna() | j[c + "_new"].notna()
                rows.append({"table": name, "column": c, "rows_before": int((before & both).sum()), "max_gap_before": float(gap[before].max()), "nan_mismatch_before": int((j[c].isna() != j[c + "_new"].isna())[before].sum()),
                             "rows_after": int((~before & both).sum()), "changed_after_pct": float((gap[~before] > 1e-9).mean() * 100)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "leak_model.csv", index=False)
    print(t.to_string())
    if (t.max_gap_before > 1e-9).any() or t.nan_mismatch_before.any():
        raise SystemExit("기준일 뒤에 공개된 정답이 예측에 들어갔습니다")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["frame", "model"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cut", default="2023-06-01")
    args = parser.parse_args()
    if args.step == "frame":
        frame(args.data_dir, args.out)
    else:
        model(args.out, args.work, args.cut)


if __name__ == "__main__":
    main()
