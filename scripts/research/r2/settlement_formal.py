"""묶음 C 정식 시험: 가락시장 거래량·등급·크기가 도매가를 앞서는지 2020~2026년으로 채점한다. 계획은 00의 덧붙임 7.

    python scripts/research/r2/settlement_formal.py --data-dir data --out data/processed/research-r2
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import daily as D
import judge as J
import numpy as np
import pandas as pd
import settlement as C
import short_term as S

PERIODS = {"SELECT": (2021, 2022), "CONFIRM": (2023, 2026), "MIN_YEARS": 3}  # 네 해 모두 나아야 통과, 세 해면 보류(decide)
TARGETS = ("d1", "d3", "d7", "d14", "d21", "d30", "avg7", "avg30")
START, FIRST, DELAY = "2020-03-15", 2021, 1
SEEN = {"onion": (2023,), "garlic": (2023,)}  # 앞의 탐색에서 이미 본 확인 연도
KINDS = {"onion": r"^(?!깐|자주).*양파", "garlic": r"^깐마늘", "apple": r"^(?:후지|미시마|후지후브락스)$", "pear": r"^신고$"}
BIG = {"apple": (280, 200), "pear": (600, 430)}  # 한 개 무게(g): 큰 과일의 아래 끝, 작은 과일의 위 끝
SIGNALS = {
    "vegetable": {"gap": ["auction_gap"], "qty": ["qty_week", "qty_month"],
                  "gap_qty": ["auction_gap", "qty_week", "qty_month", "won_week", "price_x_qty"],
                  "quality": ["high_share", "origin_hhi", "import_share"]},
    "fruit": {"gap": ["auction_gap"], "qty": ["qty_week", "qty_month"], "good": ["good_week", "good_month"],
              "size": ["big_share", "size_gap", "big_holiday"]},
}
HOLIDAYS = pd.to_datetime(["2020-01-25", "2020-10-01", "2021-02-12", "2021-09-21", "2022-02-01", "2022-09-10", "2023-01-22",
                           "2023-09-29", "2024-02-10", "2024-09-17", "2025-01-29", "2025-10-06", "2026-02-17", "2026-09-25",
                           "2027-02-07"])


def signals_of(item: str) -> dict[str, list[str]]:
    s = SIGNALS["fruit" if item in BIG else "vegetable"]
    return {k: [c for c in v if not (c == "import_share" and item == "garlic")] for k, v in s.items()}


def read(folder: Path) -> tuple[pd.DataFrame, dict]:
    """원본 줄. 이상한 단가는 그날의 중앙값에만 견줘 뒤의 자료가 섞이지 않는다."""
    use = ("SALEDATE", "SMALLNAME", "DANQ", "SIZENAME", "LVNAME", "SANNAME", "TOTQTY", "TOTAMT")
    seen, rows, n = set(), [], 0
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r, n = json.loads(line), n + 1
            key = tuple(str(v) for v in r.values())
            if key not in seen:
                seen.add(key)
                rows.append([r.get(c) for c in use])
    d = pd.DataFrame(rows, columns=["date", "kind", "box", "size", "level", "origin", "kg", "amount"])
    for c in ("box", "kg", "amount"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["date"] = pd.to_datetime(d.date.astype(str))
    for c in ("kind", "size", "level", "origin"):
        d[c] = d[c].fillna("").astype(str).str.strip()
    bad = ~((d.kg > 0) & (d.amount > 0))
    good = d[~bad].assign(won=lambda x: x.amount / x.kg)
    middle = good.groupby("date").won.transform("median")
    ok = good.won.between(middle / 10, middle * 10)
    return good[ok], {"rows": n, "exact_duplicates": n - len(d), "nonpositive": int(bad.sum()), "odd_price": int((~ok).sum()),
                      "days": int(d.date.nunique()), "from": str(d.date.min().date()), "to": str(d.date.max().date())}


def grams(d: pd.DataFrame) -> pd.Series:
    """과일 한 개의 무게(g). '20개이하'와 '특대'는 큰 것으로 보도록 무한대, 모르면 빈 값."""
    count = pd.to_numeric(d["size"].str.extract(r"^(\d+)(?:개|내)")[0], errors="coerce")
    g = d.box * 1000 / count
    return g.mask(d["size"].isin(["20개이하", "특대"]), np.inf)


def by_day(d: pd.DataFrame, item: str) -> pd.DataFrame:
    """날짜별 거래량(kg), 경락가, 등급·크기·산지·수입 비중."""
    imported = d.kind.str.contains("수입")
    main = d[d.kind.str.contains(KINDS[item]) & ~imported]
    total = lambda x: x.groupby("date").kg.sum()  # noqa: E731
    price = lambda x: x.groupby("date").amount.sum() / total(x)  # noqa: E731
    out = pd.DataFrame({"main_kg": total(main), "won": price(main)})
    out["qty"] = total(d[~imported]).reindex(out.index) if item in BIG else out.main_kg
    out["import_share"] = (total(d[imported]) / total(d)).reindex(out.index).fillna(0)
    out["high_share"] = (total(main[main.level.isin(C.HIGH)]) / out.main_kg).fillna(0)
    out["top_share"] = (total(main[main.level == "특"]) / out.main_kg).fillna(0)
    region = main.assign(r=main.origin.str.split().str[0]).groupby(["date", "r"]).kg.sum()
    out["origin_hhi"] = (region / region.groupby("date").transform("sum")).pow(2).groupby("date").sum()
    if item in BIG:
        low, high = BIG[item][1], BIG[item][0]
        g = grams(main)
        known, big, small = main[g.notna()], main[g >= high], main[g <= low]
        out["known_share"] = total(known) / out.main_kg
        out["big_share"] = (total(big).reindex(out.index).fillna(0) / total(known)).reindex(out.index)
        out["size_gap"] = np.log(price(big)) - np.log(price(small))
        out["good_kg"] = total(main[main.level.isin(C.HIGH) & ~(g <= low)])
    return out


def change(s: pd.Series, short: str = "7D", long: str = "56D") -> pd.Series:
    return s.rolling(short).mean() - s.rolling(long).mean()


def flow(q: pd.Series, short: int, long: int) -> pd.Series:
    """최근 물량을 긴 기간의 같은 길이 평균과 견준 로그 비."""
    return np.log(q.rolling(f"{short}D").sum()) - np.log(q.rolling(f"{long}D").sum() * short / long)


def before_holiday(days: pd.DatetimeIndex, within: int = 30) -> np.ndarray:
    """다음 명절까지 1~within일 남은 날."""
    left = np.array([(HOLIDAYS[HOLIDAYS.searchsorted(x)] - x).days for x in days])
    return (left >= 1) & (left <= within)


def features(day: pd.DataFrame, price: pd.Series, item: str, delay: int = DELAY) -> pd.DataFrame:
    """조사일마다 delay일 전까지 끝난 거래로 만든 신호."""
    day = day.assign(won=np.log(day.won))
    s = pd.DataFrame({"qty_week": flow(day.qty, 7, 28), "qty_month": flow(day.qty, 28, 84)})
    week = day.won.rolling("7D").mean()
    s["won_week"] = week - week.shift(5)
    s["price_x_qty"] = s.won_week * s.qty_week
    for c in ("high_share", "top_share", "origin_hhi", "import_share"):
        s[c] = change(day[c])
    if item in BIG:
        s["good_week"], s["good_month"] = flow(day.good_kg.fillna(0), 7, 28), flow(day.good_kg.fillna(0), 28, 84)
        s["big_share"], s["size_gap"] = change(day.big_share), change(day.size_gap)
    s["won"] = day.won
    s = s.replace([np.inf, -np.inf], np.nan)
    s.index = s.index + pd.Timedelta(days=delay)
    out = s.reindex(price.index, method="ffill", limit=None, tolerance=pd.Timedelta(days=5))
    gap = out.pop("won") - price
    out["auction_gap"] = gap - gap.rolling("60D", min_periods=20).mean()
    if item in BIG:
        out["big_holiday"] = out.big_share * before_holiday(out.index)
    return out


def run(f: pd.DataFrame, item: str, target: str, best: str) -> pd.DataFrame:
    """해마다 1월 1일에 그때까지 답이 나온 날로 남은 오차를 배운다."""
    f = f[(f.index >= START) & f.auction_gap.notna() & f.qty_month.notna()].copy()
    f["model"], out = f[best], []
    end = D.target_end(f.index, target)
    for year in range(FIRST, S.LAST + 1):
        learn = f[(end < pd.Timestamp(year, 1, 1)) & f.actual.notna()]
        test = f[f.index.year == year].copy()
        for name, cols in signals_of(item).items():
            for head, base in (("", "last"), ("best_", "model")):
                fit = S.ridge_fit(learn[cols].to_numpy(), (learn.actual - learn[base]).to_numpy())
                test[head + name] = test[base] + fit(test[cols].to_numpy())
        out.append(test)
    return pd.concat(out).reset_index()


def decide(p: pd.DataFrame, item: str, target: str) -> pd.DataFrame:
    """00의 기준에 덧붙임 7의 햇수, 묶음 A, 처음 보는 해 조건을 더한다."""
    names = [h + n for n in signals_of(item) for h in ("", "best_")]
    with mock.patch.multiple(J, **PERIODS):
        t = J.judge(p, target, names)
        same = J.judge(p, target, names, base="model").set_index("candidate")
        fresh = J.judge(p[~p.date.dt.year.isin(SEEN.get(item, ()))], target, names).set_index("candidate")
    t["model_mape"], t["vs_model"] = t.candidate.map(same.confirm_base), t.candidate.map(same.relative_gain)
    t["years_vs_model"], t["fresh_gain"] = t.candidate.map(same.better_years), t.candidate.map(fresh.relative_gain)
    lose = (t.vs_model <= 0) | (t.years_vs_model < 3) | (t.fresh_gain <= 0)
    t.loc[(t.decision != "REJECT") & lose, "decision"] = "REJECT"
    t.loc[(t.decision == "PASS") & (t.better_years < 4), "decision"] = "HOLD"
    return t.assign(item=item)


def surges(x: pd.DataFrame, price: pd.Series, item: str) -> list[dict]:
    """물음 3, 4: 신호가 낮거나 높은 날 뒤 30일 안에 10% 넘게 오르는 비율과 해마다의 방향."""
    hi = pd.Series([price[(price.index > d) & (price.index <= d + pd.Timedelta(days=30))].max() for d in price.index], price.index)
    f = x.assign(up=(np.exp(hi - price) - 1 > 0.10).astype(float))[START:"2026-11-18"]
    rows = []
    for name, col, low in (("top_share_low", "top_share", True), ("big_share_low", "big_share", True), ("size_gap_high", "size_gap", False)):
        g = f.dropna(subset=[col])
        flag = g[col] <= g[col].quantile(0.2) if low else g[col] >= g[col].quantile(0.8)
        year = pd.DataFrame({"a": g.up[flag].groupby(g.index[flag].year).mean(), "b": g.up[~flag].groupby(g.index[~flag].year).mean()}).dropna()
        rows.append({"item": item, "question": name, "flagged_pct": g.up[flag].mean() * 100, "other_pct": g.up[~flag].mean() * 100,
                     "years_higher": int((year.a > year.b).sum()), "years": len(year), "days": int(flag.sum())})
    return rows


def holiday_moves(x: pd.DataFrame, price: pd.Series, item: str) -> list[dict]:
    """물음 2: 명절마다 앞 30일의 큰 과일 비중과 14일 뒤 움직임의 평균."""
    move = pd.Series(D.at_or_after(price, price.index + pd.Timedelta(days=14)) - price, price.index)
    rows = []
    for h in HOLIDAYS[1:-1]:
        s = slice(h - pd.Timedelta(days=30), h - pd.Timedelta(days=1))
        if x.big_share[s].notna().sum() >= 5:
            rows.append({"item": item, "holiday": str(h.date()), "big_share": x.big_share[s].mean(), "move14_pct": move[s].mean() * 100})
    return rows


def one(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, item, target, best = job
    p = run(f, item, target, best)
    return p, decide(p, item, target).assign(model=best)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--delay", type=int, default=DELAY)
    args = parser.parse_args()
    tag = "" if args.delay == DELAY else f"_delay{args.delay}"
    preds, judged = pd.read_parquet(args.out / "short_term.parquet"), pd.read_csv(args.out / "judge_A.csv")
    jobs, days, quality, up, feasts = [], [], {}, [], []
    for item in KINDS:
        trades, quality[item] = read(args.data_dir / "raw/mafra_settlement" / item)
        day = by_day(trades, item)
        days.append(day.assign(item=item))
        price = D.load(args.data_dir, item).price
        x = features(day, price, item, args.delay)
        if item in BIG:
            up += surges(x, price, item)
            feasts += holiday_moves(x, price, item)
        for target in TARGETS:
            j = judged[(judged["item"] == item) & (judged.target == target)]
            f = preds[(preds["item"] == item) & (preds.target == target)].set_index("date").join(x)
            jobs.append((f, item, target, j.loc[j["select"].idxmin(), "candidate"]))
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(one, jobs))
    d = pd.concat([t for _, t in done])
    d.to_csv(args.out / f"settlement_formal{tag}.csv", index=False)
    if not tag:
        pd.concat([p for p, _ in done]).to_parquet(args.out / "settlement_formal.parquet", index=False)
        pd.concat(days).to_csv(args.out / "settlement_formal_daily.csv")
        pd.DataFrame(up).to_csv(args.out / "fruit_surges.csv", index=False)
        pd.DataFrame(feasts).to_csv(args.out / "fruit_holidays.csv", index=False)
        (args.out / "settlement_formal_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d[d.challenger | (d.decision != "REJECT")].round(3).to_string())


if __name__ == "__main__":
    main()
