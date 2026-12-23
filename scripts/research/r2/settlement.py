"""묶음 C: 가락시장 정산정보에서 하루 거래량·경락가·등급·산지 자료를 만들고 가격을 앞서는지 살핀다(탐색, 채택 불가).

    python scripts/research/r2/settlement.py --data-dir data --out data/processed/research-r2

정산정보는 경매·정가수의로 실제 팔린 양이라 '반입량'이 아니라 거래량이다. 2020~2021년으로 배우고 2022년을 채점한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import daily as D
import numpy as np
import pandas as pd
import short_term as S
from judge import ape

LAGS = (1, 2, 3, 5, 7, 14, 21, 30, 60)
KEEP = ("SALEDATE", "CMPCD", "SMALL", "SMALLNAME", "DANQ", "POJCD", "SIZECD", "LVCD", "LVNAME", "SANCD", "SANNAME", "TOTQTY",
        "TOTAMT", "AVGAMT", "WHSALCD", "STD", "MINAMT", "MAXAMT")
HIGH = ("특", "상")


def read(folder: Path) -> tuple[pd.DataFrame, dict]:
    """원본 줄과 품질 집계. 모든 칸이 같은 줄은 한 번만 센다."""
    rows = [json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.open(encoding="utf-8")]
    raw = pd.DataFrame(rows)
    d = raw[[c for c in KEEP if c in raw]].copy()
    for c in ("TOTQTY", "TOTAMT", "AVGAMT", "DANQ"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    same = raw.astype(str).duplicated()
    d["date"] = pd.to_datetime(d.SALEDATE.astype(str))
    bad = ~((d.TOTQTY > 0) & (d.TOTAMT > 0))
    d["won"] = d.TOTAMT / d.TOTQTY
    odd = ~bad & ~d.won.between(d.won[~bad].median() / 10, d.won[~bad].median() * 10)
    quality = {"rows": len(d), "exact_duplicates": int(same.sum()), "nonpositive": int(bad.sum()), "odd_price": int(odd.sum()),
               "days": d.date.nunique(), "from": str(d.date.min().date()), "to": str(d.date.max().date())}
    return d[~same & ~bad & ~odd], quality


def by_day(d: pd.DataFrame) -> pd.DataFrame:
    """date별 거래량(kg), 가중 평균 경락가, 상위 등급 비중, 산지 집중도, 가격 흩어짐."""
    g = d.groupby("date")
    out = pd.DataFrame({"qty": g.TOTQTY.sum(), "won": g.TOTAMT.sum() / g.TOTQTY.sum(), "trades": g.size()})
    high = d[d.LVNAME.astype(str).str.strip().isin(HIGH)].groupby("date").TOTQTY.sum()
    out["high_share"] = (high / out.qty).fillna(0)
    top = d[d.LVNAME.astype(str).str.strip() == HIGH[0]].groupby("date")
    out["top_won"] = (top.TOTAMT.sum() / top.TOTQTY.sum())
    region = d.assign(r=d.SANNAME.astype(str).str.split().str[0]).groupby(["date", "r"]).TOTQTY.sum()
    out["origin_hhi"] = (region / region.groupby("date").transform("sum")).pow(2).groupby("date").sum()
    return out


def features(day: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """조사일마다 그날까지 끝난 거래로 만든 특징."""
    q, w = np.log(day.qty), np.log(day.won)
    s = pd.DataFrame(index=day.index)
    s["qty_1d"] = q - q.rolling("14D").mean()
    s["qty_week"] = np.log(day.qty.rolling("7D").sum()) - np.log(day.qty.rolling("28D").sum() / 4)
    s["qty_month"] = np.log(day.qty.rolling("28D").sum()) - np.log(day.qty.rolling("84D").sum() / 3)
    s["won_1d"] = w.diff()
    s["won_week"] = np.log(day.won.rolling("7D").mean()) - np.log(day.won.rolling("7D").mean()).shift(5)
    s["won_vs_ma"] = w - w.rolling("28D").mean()
    s["price_x_qty"] = s.won_week * s.qty_week
    s["high_share"] = day.high_share.rolling("7D").mean() - day.high_share.rolling("56D").mean()
    s["origin_hhi"] = day.origin_hhi.rolling("7D").mean() - day.origin_hhi.rolling("56D").mean()
    gap = w.reindex(price.index, method="ffill", limit=3) - price
    out = s.reindex(price.index, method="ffill", limit=3)
    out["auction_gap"] = gap - gap.rolling("60D", min_periods=20).mean()  # 경락가가 중도매가보다 먼저 움직였는지
    return out


GROUPS = {"M1_auction": ["won_1d", "won_week", "won_vs_ma", "auction_gap"], "M2_volume": ["qty_1d", "qty_week", "qty_month"],
          "M3_both": ["won_1d", "won_week", "won_vs_ma", "auction_gap", "qty_1d", "qty_week", "qty_month", "price_x_qty"],
          "M4_quality": ["won_1d", "won_week", "won_vs_ma", "auction_gap", "qty_1d", "qty_week", "qty_month", "price_x_qty",
                         "high_share", "origin_hhi"]}


def score(d: pd.DataFrame, extra: pd.DataFrame, item: str, target: str) -> dict:
    f = S.frame(d, item, target).join(extra).loc["2020-03-15":"2022-12-31"].dropna(subset=["y", "qty_week"])
    train = f[D.target_end(f.index, target) < pd.Timestamp(2022, 1, 1)]
    test = f[f.index.year == 2022]
    row = {"item": item, "target": target, "n": len(test), "last": ape(test.now, test.now + test.y).mean()}
    for name, cols in {"M0_price": [], **GROUPS}.items():
        cols = [*S.FEATURES, *cols]
        move = S.ridge_fit(train[cols].to_numpy(), train.y.to_numpy())(test[cols].to_numpy())
        row[name] = ape(test.now + move, test.now + test.y).mean()
    return row


def on_top(extra: pd.DataFrame, preds: pd.DataFrame, item: str, target: str, train_to: int = 2021, year: int = 2022) -> dict:
    """오래 배운 가격 모델(묶음 A) 위에 경락가·거래량 신호를 하나씩만 얹는다. 계수는 train_to년까지의 남은 오차로 배운다."""
    f = preds[(preds["item"] == item) & (preds.target == target)].set_index("date").join(extra).dropna(subset=["actual"])
    f = f[(f.index >= "2020-03-15")]
    train = f[(f.index.year <= train_to) & (D.target_end(f.index, target) < pd.Timestamp(train_to + 1, 1, 1))]
    test = f[f.index.year == year]
    row = {"item": item, "target": target, "year": year, "n": len(test)}
    for base in ("last", "blend"):
        row[base] = ape(test[base], test.actual).mean()
        for name, cols in {"gap": ["auction_gap"], "gap_qty": ["auction_gap", "qty_week"], "qty": ["qty_week"]}.items():
            x, y = train[cols].fillna(0).to_numpy(), (train.actual - train[base]).to_numpy()
            sd = x.std(axis=0)
            b = np.linalg.solve((x / sd).T @ (x / sd) + S.PENALTY * len(y) * np.eye(len(cols)), (x / sd).T @ y)
            row[f"{base}+{name}"] = ape(test[base] + (test[cols].fillna(0).to_numpy() / sd) @ b, test.actual).mean()
    return row


def newey_west(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """겹치는 기간 때문에 이어지는 오차를 감안한 회귀 계수와 t값."""
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    u = x * (y - x @ b)[:, None]
    meat = u.T @ u
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k]
        meat += (1 - k / (lag + 1)) * (g + g.T)
    inv = np.linalg.inv(x.T @ x)
    return b, b / np.sqrt(np.diag(inv @ meat @ inv))


def projections(d: pd.DataFrame, extra: pd.DataFrame, item: str) -> pd.DataFrame:
    """거래량·경락가가 평소보다 1 표준편차 클 때 h일 뒤 중도매가 움직임(%). 계절과 가격의 최근 움직임을 뺀다."""
    rows, p = [], d.price
    base = S.frame(d, item, "d7")[["chg1", "chg3", "chg7", "chg14", "chg30", "vs_ma30", "season_sin", "season_cos"]]
    for h in LAGS:
        move = D.at_or_after(p, p.index + pd.Timedelta(days=h)) - p
        for name in ("qty_1d", "qty_week", "qty_month", "won_1d", "won_week", "auction_gap", "high_share"):
            f = base.assign(x=extra[name], y=move).loc["2020-03-15":"2022-12-31"].replace([np.inf, -np.inf], np.nan).dropna()
            z = (f.x - f.x.mean()) / f.x.std()
            x = np.column_stack([z, f.drop(columns=["x", "y"]), np.ones(len(f))])
            b, t = newey_west(x, f.y.to_numpy(), max(5, h))
            rows.append({"item": item, "signal": name, "h": h, "effect_pct": b[0] * 100, "t": t[0], "n": len(f)})
    return pd.DataFrame(rows)


def situations(d: pd.DataFrame, extra: pd.DataFrame, item: str) -> pd.DataFrame:
    """A 거래량↑가격↑, B 거래량↑가격↓, C 거래량↓가격↑, D 거래량↓가격↓ 다음의 가격(지침 8.3의 이름)."""
    p = d.price
    up, more = extra.won_week > 0, extra.qty_week > 0
    kind = np.select([up & more, ~up & more, up & ~more], ["A", "B", "C"], "D")
    kind = np.where(extra.won_week.notna() & extra.qty_week.notna(), kind, None)
    f = pd.DataFrame({"kind": kind, "won_week": extra.won_week, "qty_week": extra.qty_week}, index=p.index)
    rows = []
    for h in (1, 3, 7, 14, 30):
        f["move"] = (np.exp(D.at_or_after(p, p.index + pd.Timedelta(days=h)) - p) - 1) * 100
        g = f.loc["2020-03-15":"2022-12-31"].dropna()
        for k, v in g.groupby("kind"):
            rows.append({"item": item, "kind": k, "h": h, "mean_pct": v.move.mean(), "up3": (v.move > 3).mean() * 100,
                         "down3": (v.move < -3).mean() * 100, "days": len(v), "spells": int(((v.index.to_series().diff().dt.days > 7).sum()) + 1),
                         "all_mean": g.move.mean()})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    quality, days, scores, lags, kinds, tops, checks = {}, [], [], [], [], [], []
    preds = pd.read_parquet(args.out / "short_term.parquet")  # 묶음 A의 예측
    for item in ("onion", "garlic"):
        d = D.load(args.data_dir, item)
        trades, quality[item] = read(args.data_dir / "raw/mafra_settlement" / item)
        day = by_day(trades)
        days.append(day.assign(item=item))
        x = features(day.loc[:"2022-12-31"], d.price)
        scores += [score(d, x, item, t) for t in ("d1", "d3", "d7", "d14", "d21", "d30", "avg7", "avg30")]
        tops += [on_top(x, preds, item, t) for t in ("d1", "d3", "d7", "d14", "d21", "d30", "avg7", "avg30")]
        lags.append(projections(d, x, item))
        kinds.append(situations(d, x, item))
        # 덧붙임 4의 중간 점검: 2020~2022년으로 배워 2023년을 채점한다. 한 해가 다 찼을 때만 한다
        later = features(day.loc[:"2023-12-31"], d.price)
        if later.auction_gap["2023"].notna().sum() > 200:
            checks += [on_top(later, preds, item, t, 2022, 2023) for t in ("d1", "d3", "d7", "d14", "d21", "d30", "avg7", "avg30")]
    pd.DataFrame(checks).to_csv(args.out / "settlement_2023.csv", index=False)
    pd.concat(days).to_csv(args.out / "settlement_daily.csv")
    pd.DataFrame(scores).to_csv(args.out / "settlement_scores.csv", index=False)
    pd.DataFrame(tops).to_csv(args.out / "settlement_on_top.csv", index=False)
    pd.concat(lags).to_csv(args.out / "settlement_lags.csv", index=False)
    pd.concat(kinds).to_csv(args.out / "settlement_situations.csv", index=False)
    (args.out / "settlement_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
