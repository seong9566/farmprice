"""R4-REV: 농업관측 월보의 생산 전망(면적 × 단수)을 발표일과 함께 뽑아, 봄·초여름 예측의 생산량을 바꿔 본다.

    python scripts/research/r4/revision.py extract --reports krei --out data/processed/research-r4      # 월보 PDF는 r2/fetch_krei.py로 받는다
    python scripts/research/r4/revision.py score --data-dir data --out data/processed/research-r4

운영은 12월호 재배면적 × 최근 5년 평균 단수를 7월 말 통계 발표 때까지 그대로 쓴다. 여기서는 예측일까지 나온 가장 새 월보의
면적과 단수를 쓴다. 표의 숫자는 띄어쓰기 없이 붙어 나오므로 '연도, 면적, 단수' 순서로 읽고 상식 범위 밖은 버린다.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "r2"), str(Path(__file__).parents[1] / "r3")]
import judge4 as J  # noqa: E402

from farmprice.model import forecast as fc  # noqa: E402
from farmprice.model.panel import build_panel  # noqa: E402

BANDS = {"onion_early": ((1500, 4500), (4500, 8500)), "onion_main": ((11000, 26000), (5000, 8500)), "garlic": ((18000, 36000), (900, 1600))}
CUTS = (1, 2, 3, 4, 5, 6)  # 이 달 가격까지 아는 예측(2월 초~7월 초)
RELEASE_DAY = 5  # cut 다음 달 5일까지 나온 월보만 쓴다. 월 가격이 나오는 때와 비슷하다
number = lambda s: float(s.replace(",", ""))  # noqa: E731


def has_production(rest: str, low: float, high: float) -> bool:
    """단수 바로 뒤에 면적 × 단수와 맞는 생산량(톤 또는 천 톤)이 있는 줄만 받는다. 월별 수입량 표(2024 11,430 6,957 …)를 면적으로 읽은 적이 있다."""
    ton = re.match(r"\d{1,3}(?:,\d{3}){1,2}", rest)
    thousand = [re.match(p, rest) for p in (r"\d{1,3},\d{3}(?:\.\d)?", r"\d{3}(?:\.\d)?", r"\d{2}(?:\.\d)")]
    values = [number(ton[0])] if ton else []
    values += [number(m[0]) * 1000 for m in thousand if m]
    return any(low * 0.97 <= v <= high * 1.03 for v in values)


def read_table(text: str, year: int) -> dict[str, tuple[float, float]]:
    """그해 산의 (면적 ha, 단수 kg/10a). 범위로 적힌 단수는 가운데 값."""
    found: dict[str, list] = {}
    for m in re.finditer(rf"(?<!\d){year}(?=\d)(\d{{1,2}},\d{{3}})(\d,\d{{3}})(?:~(\d,\d{{3}}))?", text):
        area, crop = number(m[1]), number(m[2])
        high = number(m[3]) if m[3] else crop
        if not crop <= high < crop * 1.3:
            high = crop
        for name, ((a, b), (c, d)) in BANDS.items():
            if a <= area <= b and c <= crop <= d and has_production(text[m.end():m.end() + 24], area * crop / 100, area * high / 100):
                title = text[max(0, m.start() - 75):m.start()]
                if name == "onion_main" and re.search(r"년산양파생산량", title):  # 2013~2017년 여름 월보의 '양파 전체' 표. 조생종이 이미 들어 있다
                    name = "onion_total"
                found.setdefault(name, []).append((area, (crop + high) / 2))
        rest = text[m.end():m.end() + 40]  # 한 줄에 조생종과 중만생종이 함께 있는 표
        n = re.match(r"\d{2,3},\d{3}(?:~\d{2,3},\d{3})?(\d{1,2},\d{3})(\d,\d{3})", rest)
        if n and has_production(rest[n.end():] + text[m.end() + 40:m.end() + 64], number(n[1]) * number(n[2]) / 100, number(n[1]) * number(n[2]) / 100) and BANDS["onion_main"][0][0] <= number(n[1]) <= BANDS["onion_main"][0][1] and 5000 <= number(n[2]) <= 8500:
            found.setdefault("onion_main", []).append((number(n[1]), number(n[2])))
    return {k: v[0] for k, v in found.items()}


def extract(reports: Path) -> pd.DataFrame:
    from krei_reports import pages_of

    rows = []
    for pdf in sorted((reports / "veg").glob("*.pdf")):
        day = pd.Timestamp(pdf.stem)
        if not 2 <= day.month <= 8:
            continue
        for name, (area, crop) in read_table("".join(pages_of(reports, "veg", pdf.stem)), day.year).items():
            rows.append({"published_at": day.date(), "crop_year": day.year, "kind": name, "area_ha": area, "yield_kg_10a": crop,
                         "production_t": round(area * crop / 100)})  # ha × kg/10a ÷ 100 = 톤
    d = pd.DataFrame(rows).sort_values(["kind", "published_at"])
    g = d.groupby(["kind", "crop_year"]).production_t
    d["revision"] = g.transform(lambda s: s / s.shift(1) - 1)
    d["acceleration"] = d.revision - d.groupby(["kind", "crop_year"]).revision.shift(1)
    sign = np.sign(d.revision.fillna(0))
    d["persistence"] = [int(x) for x in _runs(sign, d.kind + d.crop_year.astype(str))]
    return d


def _runs(sign: pd.Series, key: pd.Series) -> list[int]:
    out, before, run = [], None, 0
    for s, k in zip(sign, key):
        run = 0 if s == 0 else run + 1 if before == (s, k) else 1
        before = (s, k)
        out.append(run)
    return out


def known(d: pd.DataFrame, kind: str, year: int, cut: pd.Period) -> pd.Series | None:
    limit = (cut + 1).start_time.date() + pd.Timedelta(days=RELEASE_DAY - 1)
    g = d[(d.kind == kind) & (d.crop_year == year) & (pd.to_datetime(d.published_at).dt.date <= limit)]
    return g.iloc[-1] if len(g) else None


def production(d: pd.DataFrame, supply: fc.Supply, item: str, year: int, cut: pd.Period) -> tuple[float, float] | None:
    """(로그 생산량 전망, 마지막 수정률). 양파는 조생종과 중만생종을 더한다. 둘 다 나온 뒤에만 쓴다."""
    parts = [known(d, k, year, cut) for k in (("onion_early", "onion_main") if item == "onion" else ("garlic",))]
    whole = known(d, "onion_total", year, cut) if item == "onion" else None
    if whole is not None and (parts[1] is None or str(whole.published_at) >= str(parts[1].published_at)):
        parts = [whole]
    if any(p is None for p in parts):
        return None
    total = sum(p.production_t for p in parts)
    return float(np.log(total)), float(np.nansum([p.revision * p.production_t for p in parts if p.revision == p.revision]) / total)


def score(data_dir: Path, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel, rows = build_panel(data_dir, weather=False), []
    for name, item, market in (("onion", "onion", "wholesale"), ("bulb", "garlic", fc.BULB), ("clove", "garlic", "wholesale")):
        m = fc.CropModel(panel, item, market)
        skip = set(panel[(panel["item"] == item) & panel.get("bulb_carried", pd.Series(False, panel.index)).eq(True)].month) if name == "bulb" else set()
        for year in range(2013, 2027):
            for month in CUTS:
                cut = fc.ym(year, month)
                if cut not in m.prices.index or year not in m.supply.production.index:
                    continue
                got = production(d, m.supply, item, year, cut)
                try:
                    oper = m.predict(year, cut)
                    perfect = m.predict(year, cut, gap=m.supply.actual_gap(year))
                    new = m.predict(year, cut, gap=got[0] - m.supply._normal(m.supply.production, year)) if got else oper
                except (ValueError, KeyError):
                    continue
                now = oper.log_current.iloc[0]
                rows.append(pd.DataFrame({"series": name, "cut": cut, "month": oper.month, "h": oper.h, "last": now, "oper": fc.keep_near(oper, oper.log_price, now),
                                          "rev_prod": fc.keep_near(new, new.log_price, now), "perfect": fc.keep_near(perfect, perfect.log_price, now),
                                          "has_report": got is not None, "revision": got[1] if got else 0.0, "expected_gap": m.supply.expected_gap(year),
                                          "report_gap": got[0] - m.supply._normal(m.supply.production, year) if got else np.nan,
                                          "actual_gap": m.supply.actual_gap(year), "actual": [np.nan if x in skip else m.prices.get(x, np.nan) for x in oper.month]}))
    t = pd.concat(rows, ignore_index=True)
    t["date"], t["goal"] = [c.end_time for c in t.cut], t.month.astype(str)
    from short_term import ridge_fit

    t["rev_ridge"] = t.oper
    for name, g in t.groupby("series"):
        x = np.column_stack([g.revision, g.report_gap.fillna(g.expected_gap) - g.expected_gap, g.revision * g.h / 12])
        y, year = (g.actual - g.oper).to_numpy(), g.date.dt.year.to_numpy()
        for k in range(2017, 2027):
            know = (year < k) & np.isfinite(y)
            if know.sum() >= 60:
                t.loc[g.index[year == k], "rev_ridge"] = g.oper[year == k] + ridge_fit(x[know], y[know])(x[year == k])
    out = []
    for name, g in t.groupby("series", sort=False):
        for scope, q in (("보고서가 나온 예측", g[g.has_report]), ("그중 햇작물 달(7~12월)", g[g.has_report & (g.month.dt.month >= 7)])):
            for method in ("rev_prod", "rev_ridge", "perfect"):
                r = J.compare(q, method, "oper", 90)
                if r:
                    passed = not r["why"] and method == "rev_prod" and r["better_years"] >= 4
                    out.append({"series": name, "scope": scope, **r, "decision": "BACKTEST_PASSED" if passed else "EXPERIMENTAL" if not r["why"] else "REJECTED"})
    return pd.DataFrame(out), t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "score"))
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out / "krei_production_forecasts.csv"
    if args.command == "extract":
        d = extract(args.reports)
        d.round(4).to_csv(path, index=False)
        print(d.groupby("kind").agg(n=("production_t", "size"), first=("published_at", "min"), last=("published_at", "max"), years=("crop_year", "nunique")))
        return
    judged, t = score(args.data_dir, pd.read_csv(path))
    judged.round(4).to_csv(args.out / "revision_judge.csv", index=False)
    t.assign(cut=t.cut.astype(str), month=t.month.astype(str)).to_parquet(args.out / "revision.parquet", index=False)
    pd.set_option("display.width", 250)
    print(judged[["series", "scope", "method", "n", "select_base", "select", "confirm_base", "confirm", "better_years", "ci_high", "decision", "why"]].round(2).to_string())
    g = t.drop_duplicates(["series", "cut"])
    g = g[g.has_report]
    print("생산량 전망 오차(로그 %p): 운영", (g.expected_gap - g.actual_gap).abs().groupby(g.series).mean().mul(100).round(1).to_dict(),
          "월보", (g.report_gap - g.actual_gap).abs().groupby(g.series).mean().mul(100).round(1).to_dict())


if __name__ == "__main__":
    main()
