"""4.4절의 남은 결함을 고치기 전후로 재고, 2022년 4월 양파의 큰 오차를 따라간다.

    python scripts/research/r5/defects5.py --data-dir data --r4 <4차 결과> --out out/r5   # 약 1분. crops5.py 다음
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2")]
import judge5 as J  # noqa: E402
import now as N  # noqa: E402
import official as O  # noqa: E402

MAIN = ("2022-01", "2026-11")


def row(problem: str, item: str, target: str, before, after, actual, note: str = "") -> dict:
    b, a = np.asarray(before, float), np.asarray(after, float)
    y = np.asarray(actual, float)
    ok = np.isfinite(b) & np.isfinite(a) & np.isfinite(y)
    return {"problem": problem, "item": item, "target": target, "n": int(ok.sum()), "before": J.ape(b, y)[ok].mean(), "after": J.ape(a, y)[ok].mean(),
            "before_max": J.ape(b, y)[ok].max(), "after_max": J.ape(a, y)[ok].max(), "note": note}


def current_month(data_dir: Path, item: str, months: tuple[int, ...]) -> pd.DataFrame:
    """이번 달 어림 네 가지: 날마다 품종을 먼저 섞은 것(blend)과 품종마다 따로 더한 것(kinds), 조사가 끝나도 채우는 것(always)과 멈추는 것(stop)."""
    truth, month_of, rows = O.official(data_dir)[item], N.Month(data_dir, item), []
    for m in truth.index[(truth.index >= MAIN[0]) & (truth.index <= MAIN[1])]:
        if m.month not in months:
            continue
        group = O.group_of(item, m.month)
        s = O.series(data_dir, item)[group]
        for on in (8, 15, 22, 28):
            day = m.to_timestamp() + pd.Timedelta(days=on - 1)
            g = s[(s.index >= m.to_timestamp()) & (s.index <= day)]
            if g.empty:
                continue
            left = O.days_left(day)
            stop = left if (day - g.index[-1]).days < 7 else 0
            est = lambda n: float(month_of.estimate(g.index[-1], group, n, np.zeros(1))[0])  # noqa: E731, B023
            rows.append({"month": str(m), "on": on, "actual": truth[m], "blend": np.log((g.sum() + left * g.iloc[-1]) / (len(g) + left)), "always": est(left), "stop": est(stop)})
    return pd.DataFrame(rows)


def table(args) -> pd.DataFrame:
    rows = []
    c = pd.read_parquet(args.out / "dyn_crops.parquet")
    c = c[(c.k == 1) & c.goal.between(*MAIN)]
    g = c[c["item"] == "clove"]
    rows.append(row("깐마늘: 운영은 7일 평균의 움직임을 지난달 평균에 더함 → 같은 품종 묶음의 마지막 가격", "clove", "다음 달", g.oper_live, g["last"], g.actual))
    a = current_month(args.data_dir, "garlic", (6, 7))
    rows.append(row("깐마늘 6·7월: 품종을 날마다 섞음 → 품종마다 달 평균을 낸 뒤 섞음", "clove", "이번 달", a.blend, a.always, a.actual, "두 품종이 함께 조사되는 달"))
    a = current_month(args.data_dir, "onion", (4,))
    rows.append(row("양파 4월: 저장 양파와 햇양파를 날마다 섞음 → 따로 더함", "onion", "이번 달", a.blend, a.always, a.actual))
    a = current_month(args.data_dir, "apple", (10,))
    late = a[a.on >= 22]
    rows.append(row("사과 10월: 홍로 조사가 끝난 뒤에도 남은 날을 채움 → 7일 동안 조사가 없으면 멈춤", "apple", "이번 달(22·28일)", late.always, late.stop, late.actual))
    s = c[(c["item"].isin(["apple", "pear"])) & ~c.same_kind]
    for item, g in s.groupby("item"):
        rows.append(row("품종이 바뀌는 달: 4차는 예측하지 않음 → 운영 값에 지금 품종의 오차 절반을 옮김", item, "다음 달", g.oper_live, g["H_0.5"], g.actual, "before는 운영"))
    b = pd.read_parquet(args.r4 / "base_monthly.parquet")
    b = b[b.series == "bulb"]
    one, two = (b[b.h == h].set_index("month")[["oper", "actual"]] for h in (1, 2))
    j = one.join(two.oper.rename("late")).loc[MAIN[0]:MAIN[1]]
    rows.append(row("통마늘 월 가격의 발표일 가정: 다음 달 초에 안다(before) → 한 달 늦게 안다(after)", "bulb", "이번 달", j.oper, j.late, j.actual, "발표가 늦으면 이만큼 나빠진다. 실제 발표일 기록은 찾지 못함"))
    return pd.DataFrame(rows)


def reconstruction(root: Path, r4: Path) -> pd.DataFrame:
    """지금 화면에 나온 도매가 예측(10원 단위)과 과거 재구성 코드가 2026-11월까지 알고 만든 값의 차이."""
    b = pd.read_parquet(r4 / "base_monthly.parquet")
    b = np.exp(b[b.cut == "2026-11"].set_index(["series", "month"]).oper)
    web = root / "web/data"
    crops, fruit, live = (pd.read_csv(web / f"{n}/forecast.csv") for n in ("crops", "fruit", "livestock"))
    crops["series"] = np.select([crops["item"] == "onion", crops.market == "bulb"], ["onion", "bulb"], "clove")
    t = pd.concat([crops[crops.market.isin(["wholesale", "bulb"])], fruit.assign(series=fruit["item"]), live[live.market == "wholesale"].assign(series=lambda d: d["item"])])
    t["rebuilt"] = b.reindex(pd.MultiIndex.from_frame(t[["series", "month"]])).to_numpy()
    t = t.dropna(subset=["rebuilt"])
    return t.assign(gap_pct=(t.rebuilt / t.mid - 1) * 100)[["series", "month", "mid", "rebuilt", "gap_pct"]].rename(columns={"series": "item", "mid": "published"})


def onion_2022(args) -> pd.DataFrame:
    """2022년 4월 양파(실제 710원)를 기준일마다 예측한 값. 그때 알 수 있던 정보만 쓴다."""
    b = pd.read_parquet(args.r4 / "base_monthly.parquet")
    b = b[(b.series == "onion") & (b.month == "2022-04")]
    rows = [{"known_until": r.cut, "method": m, "price": np.exp(v), "actual": np.exp(r.actual)} for r in b.itertuples()
            for m, v in (("운영", r.oper), ("지금 가격 그대로", r.last), ("평년 값", r.normal), ("생산량으로 계산한 값", r.supply_only))]
    s = pd.read_parquet(args.out / "supply.parquet")
    s = s[(s.series == "onion") & (s.goal == "2022-04")].iloc[0]
    rows += [{"known_until": "2021-11", "method": n, "price": np.exp(s[c]), "actual": np.exp(s.actual)} for n, c in
             (("새 구조식(예상 생산량·재고)", "struct"), ("새 구조식(실제 생산량, 그때는 모름)", "struct_actual"), ("운영 식(실제 생산량, 그때는 모름)", "oper_actual"))]
    c = pd.read_parquet(args.out / "dyn_crops.parquet")
    c = c[(c["item"] == "onion") & (c.goal == "2022-04") & c.k.between(1, 3)]
    for r in c.itertuples():
        rows += [{"known_until": f"{r.month}-{r.on:02d}", "method": n, "price": np.exp(getattr(r, k)), "actual": np.exp(r.actual)} for n, k in
                 (("운영(월중 갱신)", "oper_live"), ("4차 stack", "stack"), ("지금 가격 그대로", "last")) if np.isfinite(getattr(r, k))]
    d = pd.DataFrame(rows)
    d["error_pct"] = (d.price / d.actual - 1) * 100
    return d


def onion_years(args) -> pd.DataFrame:
    s = pd.read_parquet(args.out / "supply.parquet")
    s = s[(s.series == "onion") & s.goal.between("2017-01", "2026-12")].dropna(subset=["actual"])
    names = {"oper": "운영", "struct": "새 구조식", "oper_actual": "운영 식+실제 생산량", "struct_actual": "새 구조식+실제 생산량", "last": "지금 가격", "normal": "평년"}
    t = pd.DataFrame({n: s.groupby("year").apply(lambda g: J.ape(g[c], g.actual).mean(), include_groups=False) for c, n in names.items()})  # noqa: B023
    f = s.drop_duplicates("year").set_index("year")
    q = s[s.phase != "old"].drop_duplicates("year").set_index("year")
    t["예상 생산량 편차 %"], t["실제 생산량 편차 %"] = np.expm1(q.gap_expected) * 100, np.expm1(q.gap_actual) * 100
    t["재고 편차 %"], t["12월 초 가격의 평년 편차 %"] = np.expm1(f.stock) * 100, np.expm1(f.now) * 100
    t["실제 가격의 평년 편차 %"] = s.groupby("year").apply(lambda g: np.expm1((g.actual - g.normal).mean()) * 100, include_groups=False)
    return t.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "r4", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name, t in (("defects", table(args)), ("reconstruction", reconstruction(HERE.parents[2], args.r4)), ("onion_2022_04", onion_2022(args)), ("onion_years", onion_years(args))):
        t.round(3).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
