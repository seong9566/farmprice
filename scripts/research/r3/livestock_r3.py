"""R3-LS: 돼지·한우 일별 경락가의 정합성 점검과 단기 예측 채점. 계획은 RESEARCH_PLAN_R3.md.

    python scripts/research/r3/livestock_r3.py --data-dir data --new dl --out data/processed/research-r3

--new에는 최근 구간(돼지 탕박 2025-02~, 한우 거세 2026~)의 일별 자료가 pork, beef 폴더로 있다.
옛 구간(구분 "전체")과 정의가 달라 가격 수준은 잇지 않고 변화율만 배운다. 새 자료가 오면 같은 명령으로 다시 채점한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "r2"))
sys.path.insert(0, str(Path(__file__).parent))
import daily as D  # noqa: E402
import judge3 as J3  # noqa: E402
import short_term as S  # noqa: E402

from farmprice.model import livestock as ls  # noqa: E402

TARGETS = ("d1", "d3", "d7", "d14", "d30", "avg7", "avg30", "next_month")
DAYS = {"d1": 1, "d3": 3, "d7": 7, "d14": 14, "d30": 30, "avg7": 7, "avg30": 30, "next_month": 30}
SCORE_FROM = {"pork": "2025-05-01", "beef": "2026-04-01"}  # 특징에 90일 과거가 필요하다
SMALL = 0.2  # 경매 마릿수가 최근 60 거래일 중앙값의 이 비율에 못 미치는 날은 가격을 쓰지 않는다(채점 전에 정함)
HOLIDAYS = pd.to_datetime(["2015-02-19", "2015-09-27", "2016-02-08", "2016-09-15", "2017-01-28", "2017-10-04", "2018-02-16", "2018-09-24",
                           "2019-02-05", "2019-09-13", "2025-01-29", "2025-10-06", "2026-02-17", "2026-09-25", "2027-02-07"])
BASELINES = {"B0_last": "현재 가격", "B1_ma7": "최근 7일 평균", "B2_ma30": "최근 30일 평균", "B3_last_year": "지난해 같은 때",
             "B4_season": "계절만", "B5_oper": "운영 월 예측", "B6_ai_season": "Chronos-2(일별)와 계절의 평균"}


def raw(folder: Path) -> pd.DataFrame:
    rows = [json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.open(encoding="utf-8")]
    d = pd.DataFrame(rows)
    return d.assign(date=pd.to_datetime(d.auctYmd)).drop_duplicates(["date", "gradeNm"])


def series(d: pd.DataFrame, item: str) -> pd.DataFrame:
    """date별 price(로그 원/kg), heads(경매 마릿수), top_share(1+ 이상 비중). 돼지는 제주 제외, 등외 제외. 소량 거래일은 뺀다."""
    amt, cnt = ("c_1101eTotAmt", "c_1101eTotCnt") if item == "pork" else ("CTotAmt", "CTotCnt")
    num = lambda g, c: pd.to_numeric(d[d.gradeNm == g].set_index("date")[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame({"won": num("등외제외", amt), "heads": num("등외제외", cnt)})
    top = num("1+", cnt) if item == "pork" else num("1++", cnt).add(num("1+", cnt), fill_value=0)
    out["top_share"] = top / out.heads
    out = out[(out.won > 0) & (out.heads > 0)].sort_index()
    usual = out.heads.rolling(60, min_periods=20).median().shift(1)
    small = out.heads < SMALL * usual
    out["price"] = np.log(out.won)
    return out[~small].assign(dropped_small=int(small.sum()))


def reconcile(d: pd.DataFrame, month_raw: pd.DataFrame, item: str, era: str) -> pd.DataFrame:
    """일별 값을 달마다 모은 것(단순 평균, 마릿수 가중)과 공식 월평균의 차이. 무게 가중은 무게 칸이 없어 계산하지 못한다."""
    amt = "c_1101eTotAmt" if item == "pork" else "CTotAmt"
    m = month_raw[month_raw.gradeNm == "등외제외"]
    if item == "pork":
        m = m[m.skinNm == ("탕박" if era == "new" else "전체")]
    else:
        m = m[m.judgeSexNm == ("거세" if era == "new" else "전체")]
    official = pd.Series(pd.to_numeric(m[amt], errors="coerce").to_numpy(), index=pd.PeriodIndex(m.startYmd.astype(str).str[:6], freq="M"))
    official = official[~official.index.duplicated()]
    g = d.groupby(d.index.to_period("M"))
    t = pd.DataFrame({"days": g.size(), "simple_mean": g.won.mean(), "heads_weighted": g.apply(lambda x: (x.won * x.heads).sum() / x.heads.sum()),
                      "official_month": official}).dropna()
    t = t[t.days >= 10]
    for c in ("simple_mean", "heads_weighted"):
        t[c + "_gap_pct"] = (t[c] / t.official_month - 1) * 100
    return t.assign(item=item, era=era).reset_index(names="month")


def features(d: pd.DataFrame, slaughter: pd.Series | None) -> pd.DataFrame:
    p, day = d.price, d.index
    x = pd.DataFrame({f"chg{k}": p.to_numpy() - D.at_or_before(p, day - pd.Timedelta(days=k)) for k in (1, 3, 7, 14, 30, 60, 90)}, index=day)
    x["vs_ma7"], x["vs_ma30"] = p - p.rolling("7D").mean(), p - p.rolling("30D").mean()
    x["season_sin"], x["season_cos"] = (f(2 * np.pi * day.dayofyear / 365.25) for f in (np.sin, np.cos))
    x["season_sin2"], x["season_cos2"] = (f(4 * np.pi * day.dayofyear / 365.25) for f in (np.sin, np.cos))
    n = np.log(d.heads)
    x["heads_week"], x["heads_month"] = n.rolling("7D").mean() - n.rolling("56D").mean(), n.rolling("28D").mean() - n.rolling("180D").mean()
    for k in range(5):
        x[f"dow{k}"] = (day.dayofweek == k).astype(float)
    start, end = day.to_period("M").to_timestamp(), (day.to_period("M") + 1).to_timestamp()
    x["workdays"] = [np.busday_count(a.date(), b.date()) for a, b in zip(start, end)]
    x["workdays_left"] = [np.busday_count(a.date(), b.date()) for a, b in zip(day, end)]
    left = np.array([(HOLIDAYS[min(HOLIDAYS.searchsorted(t), len(HOLIDAYS) - 1)] - t).days for t in day])
    x["holiday21"] = ((left >= 1) & (left <= 21)).astype(float)
    x["grade"] = d.top_share.rolling("7D").mean() - d.top_share.rolling("56D").mean()
    if slaughter is not None:  # 월 도축 마릿수는 다음 달 중순에 나온다고 보고 두 달 전 값까지만 쓴다
        s = np.log(slaughter)
        yoy = (s - s.shift(12)).shift(2)
        x["slaughter_yoy"] = yoy.reindex(day.to_period("M")).to_numpy()
    return x


BASE = ["chg1", "chg3", "chg7", "chg14", "chg30", "chg60", "chg90", "vs_ma7", "vs_ma30", "season_sin", "season_cos", "season_sin2", "season_cos2"]
HEADS = ["heads_week", "heads_month"]
SETS = {"ridge": BASE, "ridge_heads": BASE + HEADS, "ridge_heads_dow": BASE + HEADS + [f"dow{k}" for k in range(5)],
        "ridge_heads_workdays": BASE + HEADS + ["workdays", "workdays_left"], "ridge_heads_holiday": BASE + HEADS + ["holiday21"],
        "ridge_heads_grade": BASE + HEADS + ["grade"], "ridge_heads_slaughter": BASE + HEADS + ["slaughter_yoy"]}


def chronos_paths(price: pd.Series, origins: pd.DatetimeIndex, steps: int = 46) -> np.ndarray:
    """예측 시점마다 그날까지의 새 구간 일별 가격만 주고 받은 앞으로 steps 거래일의 로그 가격."""
    ai = ls.load_ai()
    level = np.exp(price)
    return np.log(ai([level[:t].to_numpy()[-512:] for t in origins], steps))


def baselines(new: pd.DataFrame, monthly: pd.Series, oper: pd.DataFrame, item: str, test: pd.DatetimeIndex, with_ai: bool) -> dict[str, pd.DataFrame]:
    """예측 대상마다 기준 B0~B6의 로그 예측. 모두 그날까지 아는 값만 쓴다."""
    p = new.price
    month = test.to_period("M")
    path = chronos_paths(p, test) if with_ai else None
    out = {}
    for target in TARGETS:
        h = DAYS[target]
        mid = test + pd.Timedelta(days=h if target.startswith("d") else h // 2)  # 목표의 가운데 날
        goal = month + 1 if target == "next_month" else mid.to_period("M")
        b = pd.DataFrame({"B0_last": p[test], "B1_ma7": np.log(np.exp(p).rolling("7D").mean())[test],
                          "B2_ma30": np.log(np.exp(p).rolling("30D").mean())[test]}, index=test)
        ago = D.at_or_before(p, mid - pd.DateOffset(years=1), 7)
        b["B3_last_year"] = np.where(np.isfinite(ago), ago, monthly.reindex(goal - 12).to_numpy())
        season, oper_value = [], []
        for t, m, g in zip(test, month, goal):
            known = monthly[monthly.index < m]  # 지난달까지의 공식 월평균
            s = ls.seasonal(known)
            season.append(s[g.month] - s[m.month])
            oper_value.append(oper.get((m - 1, g), np.nan))
        b["B4_season"] = b.B0_last + np.array(season)
        b["B5_oper"] = np.array(oper_value)
        if path is not None:
            if target.startswith("d"):
                ai = path[:, max(round(h * 5 / 7), 1) - 1]
            elif target.startswith("avg"):
                ai = np.log(np.exp(path[:, :round(h * 5 / 7)]).mean(axis=1))
            else:
                first = [np.busday_count((t + pd.Timedelta(days=1)).date(), (m + 1).to_timestamp().date()) for t, m in zip(test, month)]
                last = [a + np.busday_count((m + 1).to_timestamp().date(), (m + 2).to_timestamp().date()) for a, m in zip(first, month)]
                ai = np.array([np.log(np.exp(path[i, a:min(z, path.shape[1])]).mean()) for i, (a, z) in enumerate(zip(first, last))])
            b["B6_ai_season"] = (ai + b.B4_season) / 2
        out[target] = b
    return out


def run(old: pd.DataFrame, new: pd.DataFrame, slaughter: pd.Series | None, item: str) -> pd.DataFrame:
    """옛 구간으로 배우고, 달마다 1일에 그때까지 정답이 나온 새 구간을 더해 다시 배운다."""
    xo, xn = features(old, slaughter), features(new, slaughter)
    go, gn = D.targets(old.price), D.targets(new.price)
    test_days = new.index[new.index >= SCORE_FROM[item]]
    parts = []
    for target in TARGETS:
        yo, yn = (go[target] - old.price).to_numpy(), (gn[target] - new.price).to_numpy()
        end = D.target_end(new.index, target)
        for start in pd.period_range(test_days[0], test_days[-1], freq="M"):
            when = start.to_timestamp()
            test = (new.index.to_period("M") == start) & (new.index >= SCORE_FROM[item])
            if not test.any():
                continue
            seen = np.isfinite(yn) & (end < when)
            t = pd.DataFrame({"item": item, "target": target, "date": new.index[test], "now": new.price[test].to_numpy(),
                              "actual": gn[target][test].to_numpy()})
            for name, cols in SETS.items():
                if not set(cols) <= set(xo.columns):
                    continue
                x = np.vstack([xo.loc[np.isfinite(yo), cols].to_numpy(), xn.loc[seen, cols].to_numpy()])
                y = np.concatenate([yo[np.isfinite(yo)], yn[seen]])
                t[name] = t.now + S.ridge_fit(x, y)(xn.loc[test, cols].to_numpy())
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def legacy(old: pd.DataFrame, item: str) -> list[dict]:
    """2차 탐색을 3차 자료 읽기(이상값 규칙 포함)로 다시 계산한다: 앞 60%로 배우고 뒤 40% 채점."""
    x = features(old, None)
    cut, goals, rows = old.index[int(len(old) * 0.6)], D.targets(old.price), []
    for target in TARGETS:
        y = (goals[target] - old.price).to_numpy()
        ok = np.isfinite(y)
        train, test = ok & (D.target_end(old.index, target) < cut), ok & (old.index >= cut)
        r = {"item": item, "target": target, "n": int(test.sum()), "last": J3.ape(old.price[test], goals[target][test]).mean()}
        for name in ("ridge", "ridge_heads"):
            pred = old.price[test] + S.ridge_fit(x.loc[train, SETS[name]].to_numpy(), y[train])(x.loc[test, SETS[name]].to_numpy())
            r[name] = J3.ape(pred, goals[target][test]).mean()
        rows.append(r)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-ai", action="store_true")
    args = parser.parse_args()
    panel = ls.build_panel(args.data_dir)
    kill = pd.read_csv(args.data_dir / "raw/kmta/slaughter.csv")
    kill.index = pd.PeriodIndex(kill.month, freq="M")
    op = pd.read_csv(args.out / "livestock_monthly_predictions.csv")
    recon, preds, judged, old_way, quality = [], [], [], [], {}
    for item in ("pork", "beef"):
        raw_old, raw_new = raw(args.data_dir / "raw/ekape_auction" / item), raw(args.new / item)
        old, new = series(raw_old, item), series(raw_new, item)
        quality[item] = {era: {"from": str(d.index.min().date()), "to": str(d.index.max().date()), "days": len(d),
                               "dropped_small_days": int(d.dropped_small.iloc[0])} for era, d in (("old", old), ("new", new))}
        month_raw = pd.DataFrame([json.loads(x) for f in sorted((args.data_dir / "raw/ekape_auction_month" / item).glob("*.jsonl"))
                                  for x in f.open(encoding="utf-8")])
        recon += [reconcile(old, month_raw, item, "old"), reconcile(new, month_raw, item, "new")]
        old_way += legacy(old, item)
        monthly = ls.log_prices(panel, item, "wholesale")
        o = op[op.series == item]
        oper = {(pd.Period(a, "M"), pd.Period(b, "M")): np.log(v) for a, b, v in zip(o.last_observation_month, o.target_month, o.predicted)}
        p = run(old, new, kill["pork" if item == "pork" else "hanwoo"], item)
        test = pd.DatetimeIndex(p.date.unique())
        base = baselines(new, monthly, oper, item, test, not args.no_ai)
        for target, g in p.groupby("target", sort=False):
            g = g.join(base[target], on="date").assign(goal=lambda x: (x.date + pd.Timedelta(days=DAYS[target])).dt.to_period("M").astype(str))
            preds.append(g)
            methods = [c for c in g.columns if c.startswith(("ridge", "B")) and c != "B0_last" and g[c].notna().any()]
            for b in ("B0_last", "B5_oper"):
                e = J3.evaluate(g, DAYS[target], [m for m in methods if m != b], b, "ridge_heads", select=None, confirm=(2025, 2026))
                judged.append(e.assign(item=item, target=target))
    p = pd.concat(preds, ignore_index=True)
    p.to_parquet(args.out / "livestock_daily_r3.parquet", index=False)
    j = pd.concat(judged, ignore_index=True)
    # 주 후보는 B0과 B5를 모두 이겨야 한다. 한우는 정의가 다른 자료로 배워 한 해만 채점하므로 최고 INCONCLUSIVE
    both = j[j.primary].pivot_table(index=["item", "target"], columns="base", values="decision", aggfunc="first")
    order = ["REJECTED", "INCONCLUSIVE", "BACKTEST_PASSED"]
    final = both.apply(lambda r: min(r, key=order.index), axis=1).rename("final").reset_index()
    final.loc[(final["item"] == "beef") & (final.final == "BACKTEST_PASSED"), "final"] = "INCONCLUSIVE"
    j.round(4).to_csv(args.out / "livestock_daily_r3_judge.csv", index=False)
    final.to_csv(args.out / "livestock_daily_r3_final.csv", index=False)
    r = pd.concat(recon, ignore_index=True)
    r.round(3).to_csv(args.out / "livestock_reconcile.csv", index=False)
    pd.DataFrame(old_way).round(3).to_csv(args.out / "livestock_legacy_rerun.csv", index=False)
    (args.out / "livestock_daily_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=1), encoding="utf-8")
    table = p.groupby(["item", "target"]).apply(lambda g: pd.Series(
        {c: J3.ape(g[c], g.actual)[np.isfinite(g[c]) & np.isfinite(g.actual)].mean() for c in g.columns if c.startswith(("ridge", "B"))}
        | {"n": int(g.actual.notna().sum())}), include_groups=False)
    table.round(3).to_csv(args.out / "livestock_daily_r3.csv")
    pd.set_option("display.width", 250)
    print(json.dumps(quality, ensure_ascii=False))
    print(r.groupby(["item", "era"])[["simple_mean_gap_pct", "heads_weighted_gap_pct"]].agg(lambda x: x.abs().mean()).round(3))
    print(pd.DataFrame(old_way).round(2).to_string())
    print(table.round(2).to_string())
    print(final.to_string())


if __name__ == "__main__":
    main()
