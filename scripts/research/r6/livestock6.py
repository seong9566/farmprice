"""6차 축산 자료 점검: 일별을 모은 값과 공식 월 가격의 차이, 부위별 가격으로의 전달, 소매 일별의 대체 신호.

    python scripts/research/r6/livestock6.py --data-dir data --dl dl --new new6 --out out/r6

협회와 다봄의 원값은 내보낼 수 없어 결과에는 달 집계와 차이율, 탄력성, 오차율만 남긴다. 경락가는 정육점 매입가가 아니다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r5")]
import fetch_kmta_daily as K  # noqa: E402
import intl6 as I  # noqa: E402

LAGS, MIN_DAYS, MIN_LEARN = 4, 10, 36
HOLD = {"pork": ("2022-08", "2025-01"), "beef": ("2023-01", "2025-12")}  # holdout6가 한 번만 채점할 구간. 여기서 신호를 재지 않는다


def lines(folder: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.open(encoding="utf-8")])


# 정의 비교 ---------------------------------------------------------------------------------------------------

def ekape(folder: Path, item: str, skin: str) -> dict[str, pd.DataFrame]:
    d = lines(folder / item)
    d = d.assign(date=pd.to_datetime(d.auctYmd)).drop_duplicates(["date", "gradeNm"])
    out, area = {}, {"제주 제외": "c_1101eTot", "제주 포함": "CTot"} if item == "pork" else {"": "CTot"}
    for grade, name in (("등외제외", "등외 제외"), ("평균", "등외 포함")):
        g = d[d.gradeNm == grade].set_index("date")
        for where, col in area.items():
            t = pd.DataFrame({"price": pd.to_numeric(g[f"{col}Amt"], errors="coerce"), "heads": pd.to_numeric(g[f"{col}Cnt"], errors="coerce")})
            out[", ".join(filter(None, (skin, where, name)))] = t
    return out


def kmta_column(folder: Path, column: str) -> pd.DataFrame:
    """협회 화면의 전국(제주 포함) 가격과 두수."""
    seen = {}
    for f in sorted(folder.glob("pork*_daily.jsonl")):
        for x in f.open(encoding="utf-8"):
            r = json.loads(x)
            names = r["rows"][0][1:]
            own = next((c for c in r["rows"] if c and c[0] == "전국"), None)
            if own and column in names:
                i = 1 + 3 * names.index(column)
                seen[r["date"]] = {"price": K.number(own[i]), "heads": K.number(own[i + 2])}
    d = pd.DataFrame.from_dict(seen, orient="index")
    return d.set_axis(pd.to_datetime(d.index)).sort_index()


def reconcile(data_dir: Path, dl: Path, new: Path) -> pd.DataFrame:
    """A는 공식 월 가격과 정의가 같은 일별, B는 다른 일별. weighted는 마릿수 가중(공식은 중량 가중이라 조금 다르다)."""
    kmta, week = data_dir / "raw/kmta_daily", pd.read_csv(new / "kmta_week/daily.csv", parse_dates=["date"])
    week = {k: g.set_index("date")[["price", "heads"]] for k, g in week.assign(k=week["item"] + week.definition).groupby("k")}
    official_name = {"pork": "탕박, 제주 제외, 등외 제외", "beef": "한우 거세, 등외 제외"}
    sets = [("pork", "축평원 일별(전체)", k, d) for k, d in ekape(data_dir / "raw/ekape_auction", "pork", "탕박+박피").items()]
    sets += [("pork", "축평원 일별(탕박)", k, d) for k, d in ekape(dl, "pork", "탕박").items()]
    sets += [("beef", "축평원 일별(전체)", k, d) for k, d in ekape(data_dir / "raw/ekape_auction", "beef", "소 전체(육우 포함)").items()]
    sets += [("beef", "축평원 일별(거세)", k, d) for k, d in ekape(dl, "beef", "한우 거세").items()]
    sets += [("pork", "협회 일별 화면", official_name["pork"], K.load(kmta, "pork")), ("pork", "협회 일별 화면", "탕박, 제주 포함, 등외 제외", kmta_column(kmta, "탕박")),
             ("pork", "협회 일별 화면", "박피, 제주 포함, 등외 제외", kmta_column(kmta, "박피")), ("beef", "협회 일별 화면", "한우 전체(암소·비거세 포함), 등외 제외", K.load(kmta, "beef")),
             ("pork", "협회 주간 시황", official_name["pork"], week["pork탕박"]), ("pork", "협회 주간 시황", "탕박, 제주 포함, 등외 제외", week["pork_all탕박"])]
    sets += [("beef", "협회 주간 시황", f"한우 {k[4:]}, 등외 제외", d) for k, d in week.items() if k.startswith("beef")]
    parts = []
    for item, era, definition, d in sets:
        d = d[(d.price > 0) & (d.heads > 0)]
        g = d.assign(won=d.price * d.heads).groupby(d.index.to_period("M"))
        t = pd.DataFrame({"days": g.size(), "simple": g.price.mean(), "weighted": g.won.sum() / g.heads.sum()})
        t["official"] = np.exp(I.official(data_dir, item)).reindex(t.index)
        t = t[t.days >= MIN_DAYS].dropna()
        parts.append(t.assign(item=item, era=era, definition=definition, matches_official="A" if definition == official_name[item] else "B").rename_axis("month").reset_index())
    t = pd.concat(parts, ignore_index=True).assign(month=lambda d: d.month.astype(str))
    for c in ("simple", "weighted"):
        t[f"gap_{c}_pct"] = (t[c] / t.official - 1) * 100
    return t[["item", "month", "era", "definition", "matches_official", "days", "simple", "weighted", "official", "gap_simple_pct", "gap_weighted_pct"]].round(3)


def same_days(dl: Path, new: Path) -> pd.DataFrame:
    """주간 시황에서 읽은 하루하루가 축평원 일별과 같은가(겹치는 날)."""
    week = pd.read_csv(new / "kmta_week/daily.csv", parse_dates=["date"])
    a = ekape(dl, "pork", "탕박")
    rows = []
    for name, key in (("pork", "탕박, 제주 제외, 등외 제외"), ("pork_all", "탕박, 제주 포함, 등외 제외")):
        w = week[week["item"] == name].set_index("date")
        t = w[["price", "heads"]].join(a[key], rsuffix="_ekape").dropna()
        gap = (t.price / t.price_ekape - 1).abs() * 100
        rows.append({"item": name, "days": len(t), "same_price": int((gap == 0).sum()), "same_heads": int((t.heads == t.heads_ekape).sum()), "worst_pct": gap.max()})
    return pd.DataFrame(rows)


# 부위별 전달 --------------------------------------------------------------------------------------------------

def retail(data_dir: Path, item: str) -> pd.DataFrame:
    d = lines(data_dir / f"raw/retail_price/{item}")
    d = d[d.sgg_nm == "전국"]
    name = np.where(d.item_nm.str.startswith("수입"), "수입 ", "") + d.vrty_nm + np.where(d.grd_nm.str.contains("등급"), " " + d.grd_nm, "")
    return pd.DataFrame({"date": pd.to_datetime(d.exmn_ymd), "part": name, "won": pd.to_numeric(d.exmn_dd_prc, errors="coerce")}).pivot_table(index="date", columns="part", values="won")


def cut_prices(data_dir: Path) -> dict[str, tuple[str, pd.DataFrame]]:
    box = {}
    for item in ("pork", "beef"):
        d = lines(data_dir / f"raw/ekape_consumer/{item}")
        part = d.itemNm + np.where(d.grdNm == "00", "", " " + d.grdNm)
        w = pd.DataFrame({"month": pd.PeriodIndex(d.standYm, freq="M"), "part": part, "won": pd.to_numeric(d.ntslPrc, errors="coerce")}).pivot_table(index="month", columns="part", values="won")
        box[f"소비자가격(축평원 월), {item}"] = (item, w)
        r = retail(data_dir, item)
        box[f"소매가격(aT 일별의 월평균), {item}"] = (item, r.groupby(r.index.to_period("M")).mean())
    p = pd.read_csv(data_dir / "raw/ekape_part_price/pork_part_price_month.csv", index_col="month")
    box["식육포장가격(다봄 월), pork"] = ("pork", p.set_axis(pd.PeriodIndex(p.index, freq="M")))
    return box


def fit_lags(price: pd.Series, driver: pd.Series, lags: int) -> dict:
    """한 달 변화끼리의 분포 시차. 표준오차는 Newey-West."""
    move, up = price.diff(), driver.diff()
    x = pd.DataFrame({k: up.shift(k) for k in range(lags)}).reindex(price.index)
    t = pd.concat([move.rename("y"), x], axis=1).dropna()
    if len(t) < MIN_LEARN:
        return {}
    one = np.ones(len(t))
    b, v = I.hac(t.y.to_numpy(), np.column_stack([t.drop(columns="y"), one]), 3)
    w = np.r_[np.ones(lags), 0]
    total, se = w @ b, math.sqrt(w @ v @ w)
    z = t.drop(columns="y").to_numpy()
    b2, v2 = I.hac(t.y.to_numpy(), np.column_stack([np.maximum(z, 0), np.minimum(z, 0), one]), 3)
    diff = np.r_[np.ones(lags), -np.ones(lags), 0]
    p = math.erfc(abs(diff @ b2) / math.sqrt(diff @ v2 @ diff) / math.sqrt(2))
    r2 = 1 - np.var(t.y - np.column_stack([z, one]) @ b) / np.var(t.y)
    return {"n": len(t), "first": str(t.index[0]), "last": str(t.index[-1]), **{f"lag{k}": b[k] for k in range(lags)}, "total": total, "total_low": total - 1.645 * se, "total_high": total + 1.645 * se,
            "up_total": b2[:lags].sum(), "down_total": b2[lags:2 * lags].sum(), "asymmetry_p": p, "r2": r2, "lag_months_mean": sum(k * b[k] for k in range(lags)) / total if total > 1.645 * se else np.nan}


def next_month(price: pd.Series, auction: pd.Series, ahead: pd.Series) -> dict:
    """그때까지의 자료로 배우고 운영 경락가 예측(기준 달)을 넣어 다음 값을 맞춘 오차율. flat은 지난달 값 그대로."""
    up, errors = auction.diff(), []
    x = pd.DataFrame({k: up.shift(k) for k in range(LAGS)})
    t = pd.concat([price.diff().rename("y"), x], axis=1)
    for cut in price.dropna().index:
        learn = t[:cut].dropna()
        if len(learn) < MIN_LEARN or cut not in ahead or not np.isfinite(price.get(cut + 1, np.nan)):
            continue
        b = np.linalg.lstsq(np.column_stack([learn.drop(columns="y"), np.ones(len(learn))]), learn.y, rcond=None)[0]
        guess = price[cut] + np.r_[ahead[cut] - auction[cut], [up[cut - k] for k in range(LAGS - 1)], 1] @ b
        errors.append([abs(np.exp(g - price[cut + 1]) - 1) * 100 for g in (guess, price[cut])])
    return dict(zip(("oos_n", "oos_mape", "oos_flat_mape"), (len(errors), *np.mean(errors, axis=0)))) if errors else {}


def transmission(data_dir: Path, new: Path) -> pd.DataFrame:
    b = I.base(data_dir)
    src = I.load(data_dir, new, b)
    path = {i: g[g.h == 1].set_index("cut").oper for i, g in b.groupby("item")}
    official, rows = {i: I.official(data_dir, i) for i in ("pork", "beef")}, []
    box = cut_prices(data_dir)
    for source, (item, wide) in box.items():
        wide = np.log(wide.where(wide > 0)).reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
        for part in wide:
            foreign = part.startswith("수입")
            jobs = [("원화 수입 단가(CIF, 석 달 합)", src.cost[item], 6), ("원/달러 환율", src.fx, 6)] if foreign else [("경락가(공식 월)", official[item], LAGS)]
            for driver, s, lags in jobs:
                r = fit_lags(wide[part], s, lags)
                if r:
                    more = {} if foreign else next_month(wide[part], official[item], path[item])
                    rows.append({"source": source, "part": part, "driver": driver, **r, **more})
    r = np.log(box["소매가격(aT 일별의 월평균), pork"][1])
    rows.append({"source": "소매가격(aT 일별의 월평균), pork", "part": "수입 삼겹살", "driver": "국산 삼겹살 소매가", **fit_lags(r["수입 삼겹살"], r["삼겹살"], 3)})
    t = pd.DataFrame(rows)
    t["use"] = np.where(t.source.str.startswith("식육포장"), "가공장 판매가. 원값 공개 불가(다봄 승낙 필요)", "매장에서 소비자가 내는 값. 목표 가격으로 쓸 수 있음")
    none = pd.DataFrame([{"source": "없음", "part": "모든 부위", "driver": "-", "use": "정육점이 실제로 사는 값(납품가)은 공개 자료가 없어 추정하지 못함"}])
    return pd.concat([t, none], ignore_index=True).round(4)


# 소매 일별이 경락가 일별을 대신하는가 ------------------------------------------------------------------------------

def proxy(data_dir: Path, dl: Path) -> pd.DataFrame:
    """기준 달 1~22일의 소매가 변화로 그달 운영 예측의 오차를 줄일 수 있는가. 경락가 일별로 같은 일을 한 것과 견준다."""
    b, rows = I.base(data_dir), []
    for item, part in (("pork", "삼겹살"), ("beef", "등심 1등급")):
        shop = retail(data_dir, item)[part].dropna()
        old, new = next(iter(ekape(data_dir / "raw/ekape_auction", item, "").values())), next(iter(ekape(dl, item, "").values()))
        auction = pd.concat([old if item == "beef" else pd.concat([K.load(data_dir / "raw/kmta_daily", "pork")["2019-07-01":], old[:"2019-06-30"]]), new]).price.dropna().sort_index()
        both = {}
        for name, s in (("소매 일별", shop), ("경락가 일별", auction)):
            months = s.index.to_period("M")
            early = s[s.index.day <= 22]
            both[name] = np.log(early.groupby(early.index.to_period("M")).mean()) - np.log(s.groupby(months).mean()).shift(1)
        g = b[(b["item"] == item) & (b.h == 1)].set_index("goal")
        t = pd.DataFrame({"y": g.actual - g.oper, "jump": g.oper - g["last"], **both}).loc["2018-02":].dropna()
        t = t[(t.index < HOLD[item][0]) | (t.index > HOLD[item][1])]
        for name in both:
            z, y = (t[name] - t.jump if name == "경락가 일별" else t[name]).to_numpy(), t.y.to_numpy()
            guess = np.array([(z[:k] @ y[:k]) / (z[:k] @ z[:k] * (1 + 24 / k)) * z[k] if k >= 24 else np.nan for k in range(len(z))])
            ok = np.isfinite(guess)
            act = g.actual.reindex(t.index).to_numpy()
            err = lambda p: float(np.mean(np.abs(np.exp(p - act[ok]) - 1)) * 100)  # noqa: E731
            base = g.oper.reindex(t.index).to_numpy()
            rows.append({"item": item, "signal": name, "months": len(t), "corr_with_oper_error": np.corrcoef(z, y)[0, 1], "corr_with_price_change": np.corrcoef(t[name], t.y + t.jump)[0, 1],
                         "tested": int(ok.sum()), "oper_mape": err(base[ok]), "corrected_mape": err((base + guess)[ok])})
    return pd.DataFrame(rows).round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "dl", "new", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    t = reconcile(args.data_dir, args.dl, args.new)
    t.to_csv(args.out / "livestock_reconciliation.csv", index=False)
    a = t.assign(abs_simple=t.gap_simple_pct.abs(), abs_weighted=t.gap_weighted_pct.abs())
    print(a.groupby(["item", "matches_official", "era", "definition"]).agg(first=("month", "min"), last=("month", "max"), months=("month", "size"), simple=("abs_simple", "mean"), weighted=("abs_weighted", "mean"),
                                                                         bias=("gap_weighted_pct", "mean"), worst=("abs_weighted", "max")).round(2).to_string())
    print(same_days(args.dl, args.new).to_string())
    c = transmission(args.data_dir, args.new)
    c.to_csv(args.out / "cut_transmission.csv", index=False)
    print(c.drop(columns="use").round(2).to_string())
    p = proxy(args.data_dir, args.dl)
    p.to_csv(args.out / "retail_proxy.csv", index=False)
    print(p.to_string())


if __name__ == "__main__":
    main()
