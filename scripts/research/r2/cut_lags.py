"""묶음 W3: 돼지 경락가가 부위별 식육포장가격에 몇 달에 걸쳐 닿는지 재고, 그 시차를 쓴 예측을 채점한다.

    python scripts/research/r2/cut_lags.py --data-dir data --r1 data/processed/research-r1 --out data/processed/research-r2

계획은 00_RESEARCH_PLAN.md의 덧붙임 3. 부위별 값은 다봄 자료라 분석에만 쓰고 결과에 가격을 싣지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))

from compare_cuts import CUTS, FIRST, LEADS, MIN_PAIRS, slope  # noqa: E402

LAGS = 4  # 그달과 앞선 석 달


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]), y, rcond=None)[0]


def reach(price: pd.Series, auction: pd.Series) -> dict[str, float]:
    """전 기간 설명용. 경락가 10% 변화가 달마다 부위 가격에 닿는 몫(%)과, 오를 때·내릴 때 석 달 안에 닿는 몫."""
    move, up = price.diff(), auction.diff()
    lags = {f"lag{k}": up.shift(k) for k in range(LAGS + 1)}
    d = pd.DataFrame(lags | {"y": move}).dropna()
    b = ols(d.drop(columns="y").to_numpy(), d.y.to_numpy())[1:]
    fit = ols(d.drop(columns="y").to_numpy(), d.y.to_numpy())
    left = d.y - np.column_stack([np.ones(len(d)), d.drop(columns="y")]) @ fit
    out = {f"lag{k}": 10 * v for k, v in enumerate(b)} | {"total": 10 * b.sum(), "r2": 1 - left.var() / d.y.var(), "months": len(d)}
    for name, part in (("up", up.clip(lower=0)), ("down", up.clip(upper=0))):
        d[name] = sum(part.shift(k) for k in range(3))
    both = ols(d[["up", "down"]].to_numpy(), d.y.to_numpy())
    return out | {"up3": 10 * both[1], "down3": 10 * both[2]}


def forecast(price: pd.Series, auction: pd.Series, path: pd.Series, h: int, cut: pd.Period, gap: bool) -> float:
    """cut까지의 자료로 배우고, 경락가 예측(path)을 넣어 h달 뒤까지 한 달씩 이어 간다. 돌려주는 값은 부위 가격의 변화(로그)."""
    a = pd.concat([auction[:cut], path])
    p = price[:cut]
    x = pd.DataFrame({k: a.diff().shift(k) for k in range(LAGS)})
    learn = x.reindex(p.index).assign(y=p.diff())
    if gap:
        both = pd.concat([p, a.reindex(p.index)], axis=1).dropna()
        level = np.polyfit(both.iloc[:, 1], both.iloc[:, 0], 1)
        learn["gap"] = (p - np.polyval(level, a.reindex(p.index))).shift(1)
    learn = learn.dropna()
    if len(learn) < MIN_PAIRS:
        return np.nan
    b = ols(learn.drop(columns="y").to_numpy(), learn.y.to_numpy())
    now = value = p.iloc[-1]
    for month in pd.period_range(cut + 1, cut + h, freq="M"):
        row = [1.0, *x.loc[month]]
        if gap:
            row.append(value - np.polyval(level, a[month - 1]))
        value += float(np.dot(b, row))
    return value - now


def guesses(price: pd.Series, auction: pd.Series, path: pd.Series, h: int, cut: pd.Period) -> dict[str, float]:
    """cut에서 h달 뒤까지 부위 가격의 변화(로그)를 네 방식으로."""
    path = path[:cut + h]
    return {"by_part": slope(price, auction, h, cut) * (path.iloc[-1] - auction[cut]), "flat": 0.0,
            "lag": forecast(price, auction, path, h, cut, False), "ecm": forecast(price, auction, path, h, cut, True)}


def shadow(parts: pd.DataFrame, auction: pd.Series, paths: dict, path: Path) -> None:
    """마지막 달에서 내다본 변화(%)만 남긴다. 다봄 값은 싣지 않는다. 이미 적은 예측은 고치지 않는다."""
    cut = auction.index[-1]
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = {(r["cut"], r["month"], r["part"]) for r in map(json.loads, old)}
    new = [{"cut": str(cut), "month": str(cut + h), "part": name,
            **{f"{k}_pct": round((np.exp(v) - 1) * 100, 2) for k, v in guesses(parts[name], auction, paths[cut], h, cut).items()}}
           for name in CUTS for h in LEADS if (str(cut), str(cut + h), name) not in done]
    path.write_text("".join(x + "\n" for x in [*old, *(json.dumps(r, ensure_ascii=False) for r in new)]), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shadow", type=Path, help="새 예측을 덧붙일 jsonl. 주면 채점하지 않는다")
    args = parser.parse_args()
    d = pd.read_csv(args.data_dir / "raw/ekape_part_price/pork_part_price_month.csv", index_col="month")
    d.index = pd.PeriodIndex(d.index, freq="M")
    parts = np.log(d.reindex(pd.period_range(d.index.min(), d.index.max(), freq="M")))
    f = pd.read_csv(args.r1 / "livestock_predictions.csv")
    f = f[f["item"] == "pork"].copy()
    f["cut"], f["month"] = (pd.PeriodIndex(f[c], freq="M") for c in ("cut", "month"))
    auction = f.drop_duplicates("cut").set_index("cut").now.sort_index()
    paths = {c: g.set_index("month").base.sort_index() for c, g in f.groupby("cut")}
    if args.shadow:
        return shadow(parts, auction, paths, args.shadow)
    rows = []
    for name in CUTS:
        price = parts[name]
        for cut in auction.index:
            for h in LEADS:
                now, actual = price.get(cut), price.get(cut + h)
                if cut + h < pd.Period(f"{FIRST}-01", freq="M") or now is None or actual is None or not np.isfinite([now, actual]).all():
                    continue
                rows.append({"part": name, "h": h, "year": (cut + h).year,
                             **{k: abs(np.exp(now + v - actual) - 1) * 100
                                for k, v in guesses(price, auction, paths[cut], h, cut).items()}})
    r = pd.DataFrame(rows).dropna()
    methods = ["by_part", "flat", "lag", "ecm"]
    yearly, out = r.groupby(["part", "year"])[methods].mean(), r.groupby("part")[methods].mean()
    for m in ("lag", "ecm"):
        out[f"{m}_years"] = (yearly[m] < yearly.by_part).groupby("part").sum()
        out[f"{m}_decision"] = np.where((out.by_part - out[m] >= 0.3) & (out[f"{m}_years"] >= 4) & (out[m] < out.flat), "HOLD", "REJECT")
    out["n"] = r.groupby("part").size()
    out = out.reindex(CUTS)
    out.to_csv(args.out / "cut_lags.csv")
    table = pd.DataFrame({name: reach(parts[name], auction) for name in CUTS}).T.rename_axis("part")
    table.to_csv(args.out / "cut_reach.csv")
    print(out.round(2).to_string(), table.round(2).to_string(), r.groupby(["part", "h"])[methods].mean().round(1).to_string(), sep="\n")


if __name__ == "__main__":
    main()
