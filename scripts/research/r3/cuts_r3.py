"""R3-CUT: 돼지 경락가가 부위별 가격에 닿는 시차, 비대칭, 재고·계절의 영향을 따지고 부위별 예측을 채점한다(최고 SHADOW).

    python scripts/research/r3/cuts_r3.py --data-dir data --r1 data/processed/research-r1 --out data/processed/research-r3

자료 둘을 따로 본다. consumer: 축평원 공개 API의 부위별 월 소비자가격(원/100g). pack: 다봄의 부위별 식육포장가격.
다봄 값은 사전 승낙 없이 제3자에게 줄 수 없어 결과에는 오차율과 계수만 남기고 가격은 싣지 않는다.
실제 납품가는 없다. 둘 다 납품가의 대리변수다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parents[2]))
import cut_lags as L  # noqa: E402
from compare_cuts import MIN_PAIRS, slope  # noqa: E402

PARTS = ("삼겹살", "목심", "갈비", "앞다리")
LEADS = (1, 2, 3, 4)
FIRST = 2021
LAGS = 4
SUMMER = (5, 6, 7, 8)


def consumer(data_dir: Path) -> pd.DataFrame:
    rows = [json.loads(x) for f in sorted((data_dir / "raw/ekape_consumer/pork").glob("*.jsonl")) for x in f.open(encoding="utf-8")]
    d = pd.DataFrame(rows)
    d = d.assign(month=pd.PeriodIndex(d.standYm, freq="M"), won=pd.to_numeric(d.ntslPrc, errors="coerce")).drop_duplicates(["month", "itemNm"], keep="last")
    wide = d.pivot(index="month", columns="itemNm", values="won")
    return np.log(wide.where(wide > 0))


def stock_gap(data_dir: Path) -> pd.DataFrame:
    """국내산 부위별 재고가 앞선 해들의 같은 달 평균보다 많은 정도(로그). 다음 달에 발표된다고 보고 한 달 늦춰 쓴다."""
    s = pd.read_csv(data_dir / "raw/kmta/pork_stock.csv")
    s = s[s.origin == "국내산"]
    s = s.assign(month=pd.PeriodIndex(s.month, freq="M")).pivot(index="month", columns="part", values="ton")
    level = np.log(s.where(s > 0))
    usual = level.groupby(level.index.month).transform(lambda x: x.shift(1).expanding(3).mean())
    return (level - usual).shift(1)


def design(price: pd.Series, auction: pd.Series, kind: str, stock: pd.Series | None) -> tuple[pd.DataFrame, np.ndarray | None]:
    """한 달 변화의 회귀식. kind: lag(시차만), ecm(+수준 차이), nardl(오름·내림 따로 +수준 차이), ecm_stock(+재고×경락가 변화)."""
    up = auction.diff()
    if kind == "nardl":
        x = pd.DataFrame({f"up{k}": up.clip(lower=0).shift(k) for k in range(LAGS)} | {f"down{k}": up.clip(upper=0).shift(k) for k in range(LAGS)})
    else:
        x = pd.DataFrame({f"lag{k}": up.shift(k) for k in range(LAGS)})
    x = x.reindex(price.index)
    level = None
    if kind != "lag":
        both = pd.concat([price, auction.reindex(price.index)], axis=1).dropna()
        level = np.polyfit(both.iloc[:, 1], both.iloc[:, 0], 1)
        x["gap"] = (price - np.polyval(level, auction.reindex(price.index))).shift(1)
    if kind == "ecm_stock" and stock is not None:
        x["stock_x_move"] = stock.reindex(price.index) * up.reindex(price.index)
    return x, level


def forecast(price: pd.Series, auction: pd.Series, path: pd.Series, h: int, cut: pd.Period, kind: str, stock: pd.Series | None) -> float:
    """cut까지의 자료로 배우고 경락가 예측(path)을 넣어 h달 뒤까지 한 달씩 이어 간 부위 가격의 변화(로그)."""
    a, p = pd.concat([auction[:cut], path]), price[:cut].dropna()
    x, level = design(p, auction[:cut], kind, stock)
    learn = x.assign(y=p.diff()).dropna()
    if len(learn) < MIN_PAIRS:
        return np.nan
    cols = list(learn.columns.drop("y"))
    b = np.linalg.lstsq(np.column_stack([np.ones(len(learn)), learn[cols]]), learn.y.to_numpy(), rcond=None)[0]
    move, value = a.diff(), p.iloc[-1]
    held = stock[:cut].dropna().iloc[-1] if kind == "ecm_stock" and stock is not None and stock[:cut].notna().any() else 0.0
    for month in pd.period_range(cut + 1, cut + h, freq="M"):
        row = {"gap": value - np.polyval(level, a[month - 1]) if level is not None else 0.0, "stock_x_move": held * move[month]}
        for k in range(LAGS):
            m = move[month - k]
            row |= {f"lag{k}": m, f"up{k}": max(m, 0.0), f"down{k}": min(m, 0.0)}
        value += float(b[0] + sum(b[i + 1] * row[c] for i, c in enumerate(cols)))
    return value - p.iloc[-1]


def premises(price: pd.Series, auction: pd.Series, stock: pd.Series | None) -> dict:
    """단위근, 공적분, 시차 수, 비대칭, 재고·계절의 영향. 전 기간 설명용이다."""
    d = pd.concat([price, auction], axis=1, keys=["p", "a"]).dropna()
    out = {"months": len(d), "adf_p_level_part": adfuller(d.p, autolag="BIC")[1], "adf_p_level_auction": adfuller(d.a, autolag="BIC")[1],
           "adf_p_diff_part": adfuller(d.p.diff().dropna(), autolag="BIC")[1], "coint_p": coint(d.p, d.a, autolag="BIC")[1]}
    move, up = d.p.diff(), d.a.diff()
    bic = {}
    for n in range(1, 7):
        x = pd.DataFrame({f"lag{k}": up.shift(k) for k in range(n)}).assign(y=move).dropna().iloc[-(len(d) - 7):]
        bic[n] = sm.OLS(x.y, sm.add_constant(x.drop(columns="y"))).fit().bic
    out["bic_lags"] = min(bic, key=bic.get)
    x, _ = design(d.p, d.a, "nardl", None)
    m = x.assign(y=move).dropna()
    fit = sm.OLS(m.y, sm.add_constant(m.drop(columns="y"))).fit()
    ups, downs = [f"up{k}" for k in range(LAGS)], [f"down{k}" for k in range(LAGS)]
    out |= {"up_total": fit.params[ups].sum(), "down_total": fit.params[downs].sum(), "up_first_month": fit.params["up0"],
            "down_first_month": fit.params["down0"], "adjust_speed": fit.params["gap"], "adjust_speed_p": fit.pvalues["gap"],
            "wald_p_total_same": float(fit.f_test(" + ".join(ups) + " = " + " + ".join(downs)).pvalue),
            "wald_p_first_month_same": float(fit.f_test("up0 = down0").pvalue)}
    x, _ = design(d.p, d.a, "ecm", None)
    x["summer_x_move"] = d.index.month.isin(SUMMER) * up
    if stock is not None:
        x["stock_x_move"] = stock.reindex(d.index) * up
    m = x.assign(y=move).dropna()
    fit = sm.OLS(m.y, sm.add_constant(m.drop(columns="y"))).fit()
    out |= {"summer_x_move": fit.params["summer_x_move"], "summer_p": fit.pvalues["summer_x_move"], "r2": fit.rsquared}
    if stock is not None:
        out |= {"stock_x_move": fit.params["stock_x_move"], "stock_p": fit.pvalues["stock_x_move"]}
    for k in range(LAGS):
        out[f"lag{k}_share_of_10pct"] = 10 * fit.params[f"lag{k}"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    f = pd.read_csv(args.r1 / "livestock_predictions.csv")
    f = f[f["item"] == "pork"].copy()
    f["cut"], f["month"] = (pd.PeriodIndex(f[c], freq="M") for c in ("cut", "month"))
    auction = f.drop_duplicates("cut").set_index("cut").now.sort_index()
    paths = {c: g.set_index("month").base.sort_index() for c, g in f.groupby("cut")}
    pack = pd.read_csv(args.data_dir / "raw/ekape_part_price/pork_part_price_month.csv", index_col="month")
    pack.index = pd.PeriodIndex(pack.index, freq="M")
    sources = {"consumer": consumer(args.data_dir), "pack": np.log(pack)}
    stock = stock_gap(args.data_dir)
    tests, rows = [], []
    for source, table in sources.items():
        table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="M"))
        for part in PARTS:
            if part not in table:
                continue
            price, held = table[part], stock.get(part)
            tests.append({"source": source, "part": part, **premises(price, auction, held)})
            for cut in auction.index:
                for h in LEADS:
                    now, actual = price.get(cut), price.get(cut + h)
                    if cut + h < pd.Period(f"{FIRST}-01", freq="M") or now is None or actual is None or not np.isfinite([now, actual]).all():
                        continue
                    path = paths[cut][:cut + h]
                    guess = {"by_part": slope(price, auction, h, cut) * (path.iloc[-1] - auction[cut]), "flat": 0.0,
                             **{k: forecast(price, auction, path, h, cut, k, held) for k in ("lag", "ecm", "nardl", "ecm_stock")}}
                    rows.append({"source": source, "part": part, "h": h, "cut": str(cut), "year": (cut + h).year,
                                 **{k: abs(np.exp(now + v - actual) - 1) * 100 for k, v in guess.items()}})
    r = pd.DataFrame(rows).dropna()
    methods = ["by_part", "flat", "lag", "ecm", "nardl", "ecm_stock"]
    judged = []
    for lead, part_rows in (("h2-4(화면)", r[r.h >= 2]), ("h1", r[r.h == 1])):
        yearly, mean = part_rows.groupby(["source", "part", "year"])[methods].mean(), part_rows.groupby(["source", "part"])[methods].mean()
        for m in methods[2:]:
            wins = (yearly[m] < yearly.by_part).groupby(["source", "part"]).sum()
            years = yearly.groupby(["source", "part"]).size()
            ok = (mean.by_part - mean[m] >= 0.3) & (wins >= np.ceil(years * 0.8)) & (mean[m] < mean.flat)
            t = mean[["by_part", "flat", m]].rename(columns={m: "candidate_mape"}).assign(
                method=m, lead=lead, better_years=wins, years=years, n=part_rows.groupby(["source", "part"]).size(), meets=ok)
            t["decision"] = np.where(t.meets & (m == "ecm"), "SHADOW", np.where(t.meets, "EXPERIMENTAL", "REJECTED"))
            judged.append(t.reset_index())
    j = pd.concat(judged, ignore_index=True)
    j.round(4).to_csv(args.out / "cuts_r3_judge.csv", index=False)
    pd.DataFrame(tests).round(4).to_csv(args.out / "cuts_r3_premises.csv", index=False)
    r.round(3).to_csv(args.out / "cuts_r3_errors.csv", index=False)  # 오차율만 있다(가격 없음)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(tests).round(3).T.to_string())
    print(j[j.lead.str.startswith("h2")].pivot_table(index=["source", "part"], columns="method", values="candidate_mape").round(2)
          .join(j[j.lead.str.startswith("h2")].groupby(["source", "part"])[["by_part", "flat"]].first().round(2)))
    print(j[j.method == "ecm"][["source", "part", "lead", "by_part", "flat", "candidate_mape", "better_years", "years", "n", "decision"]].round(2).to_string())


if __name__ == "__main__":
    main()
