"""6차 공통 표: 기준일(달력 1일~말일) × 목표 달 한 줄에 전문가 M0~M16의 재료를 모은다.

    python scripts/research/r6/frame6.py inputs --data-dir data --new dl --kmta data/raw/kmta_daily --r4 <4차 결과> --out out/r6   # 약 40초
    (Chronos-2 환경) python scripts/research/r6/frame6.py ai --out out/r6                                                       # 약 5분
    python scripts/research/r6/frame6.py build …같은 인자…
    … --week <주간 시황 daily.csv>를 주면 2022-07-20~ 빈 구간을 채운 표를 frame_holdout.parquet으로 따로 만든다(굳힌 후보를 한 번 채점할 때만)

그날까지 나온 거래와 지난달까지의 공식 월 가격만 쓴다. known_at은 목표 달 정답을 알 수 있는 날(다음 달 3일)이다. 값은 모두 로그 가격이다.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / n) for n in ("r5", "r4", "r3", "r2"))]

AHEAD = (1, 2, 3)
LIVESTOCK, CROPS = ("pork", "beef"), ("onion", "clove", "apple", "pear")
RAW = {"onion": "onion", "clove": "garlic", "apple": "apple", "pear": "pear"}
SIGNALS = ("last", "ma3", "ma7", "ma14", "ma30", "mtd", "mtd_w", "whole")
KNOWN_DAY = 3  # 지난달 공식 월 가격을 아는 날. 5차까지는 달이 끝나면 바로 안다고 보았다


def known_at(goal: pd.PeriodIndex) -> pd.DatetimeIndex:
    return (goal + 1).to_timestamp() + pd.Timedelta(days=KNOWN_DAY - 1)


def daily(args, item: str) -> pd.DataFrame:
    """5차와 같은 세 구간. --week이면 빈 구간(era 'week')을 더한다. 돼지는 공식 정의, 한우는 '전체'라 수준을 맞춰야 한다."""
    import dyn_ls as L

    d = L.daily(args, item)
    if args.week:
        w = pd.read_csv(args.week, parse_dates=["date"])
        w = w[w["item"] == item].set_index("date")[["price", "heads"]].assign(era="week")
        first = d.index[d.index < "2024-01-01"].max()
        w = w[(w.index > first) & (w.index < d.index[d.index > "2024-01-01"].min())]
        usual = w.heads.rolling(60, min_periods=20).median().shift(1)
        d = pd.concat([d, w[~(w.heads < L.SMALL * usual)]]).sort_index()
    return d


def same_definition(era: str, item: str) -> bool:
    """공식 월 가격과 정의가 같은 구간(A). 아니면 지난달 비율로 수준을 맞춘 구간(B)이다."""
    return era == "new" or (item == "pork" and era in ("old", "week"))


def leveled(d: pd.DataFrame, official: pd.Series, item: str) -> pd.DataFrame:
    """로그 가격. B 구간은 그 전달의 공식값과 일별 평균의 비율로 수준을 맞춘다(그달 1일에 이미 아는 값)."""
    month = d.index.to_period("M")
    mean = np.log((d.price * d.heads).groupby([d.era, month]).sum() / d.heads.groupby([d.era, month]).sum())
    size = d.groupby([d.era, month]).size()
    shift = []
    for era, m in zip(d.era, month):
        if same_definition(era, item):
            shift.append(0.0)
        else:
            shift.append(official.get(m - 1, np.nan) - mean[era, m - 1] if size.get((era, m - 1), 0) >= 10 else np.nan)
    return d.assign(x=np.log(d.price) + shift).dropna(subset=["x"])


class Prices:
    """로그 가격 줄을 날짜 번호 배열로 들고 있다가 기준일까지의 신호를 낸다."""

    def __init__(self, x: pd.Series, heads: pd.Series | None = None, era: pd.Series | None = None):
        self.index, self.x = x.index, x.to_numpy(float)
        self.day = x.index.to_numpy().astype("datetime64[D]").astype(int)
        self.heads = heads.reindex(x.index).to_numpy(float) if heads is not None else np.ones(len(x))
        self.era = era.to_numpy() if era is not None else np.full(len(x), "aT", object)

    def at(self, day: pd.Timestamp, left: int) -> dict | None:
        """day까지의 값만 쓴다. 이번 달 거래가 없거나 과거가 20일이 안 되면 None."""
        t = np.datetime64(day.date()).astype(int)
        end = np.searchsorted(self.day, t, side="right")
        lo = max(0, end - 90)
        if end == 0:
            return None
        use = slice(lo, end)
        keep = self.era[use] == self.era[end - 1]
        n, x, h = self.day[use][keep], self.x[use][keep], self.heads[use][keep]
        now = n > t - day.day
        if len(x) < 20 or not now.any():
            return None
        mean = lambda v: float(np.log(np.exp(v).mean()))  # noqa: E731
        back = lambda k: x[n > t - k]  # noqa: E731
        ago = lambda k: float(x[n <= t - k][-1]) if (n <= t - k).any() else np.nan  # noqa: E731
        g, gh = x[now], h[now]
        p, last = np.exp(g), float(x[-1])
        near = np.average(p[-3:], weights=gh[-3:])
        return {"date": self.index[end - 1], "era": self.era[end - 1], "seen": len(g), "left": left, "s": len(g) / (len(g) + left), "age": t - int(n[-1]),
                "last": last, "ma3": mean(x[-3:]), "ma7": mean(back(7)) if len(back(7)) else last, "ma14": mean(back(14)) if len(back(14)) else np.nan, "ma30": mean(back(30)),
                "mtd": mean(g), "mtd_w": float(np.log(np.average(p, weights=gh))), "whole": float(np.log((p @ gh + left * gh.mean() * near) / (gh.sum() + left * gh.mean()))),
                "vol": float(np.std(np.diff(x[-21:]), ddof=1)), "from_start": float(g[-1] - g[0]), **{f"chg{k}": last - ago(k) for k in (3, 7, 14, 30)}}


@lru_cache(maxsize=None)
def left_after(day: pd.Timestamp) -> int:
    import official as O

    return O.days_left(day)


@lru_cache(maxsize=None)
def calendar(day: pd.Timestamp) -> dict:
    """기준일마다 미리 아는 달력: 목표까지 남은 날, 평일 공휴일이 이틀 넘게 몰린 연휴의 앞 7일·뒤 3일."""
    import official as O

    off = O.days_off()
    near = sum((day + pd.Timedelta(days=i)).date() in off and (day + pd.Timedelta(days=i)).weekday() < 5 for i in range(-3, 8))
    left = day.days_in_month - day.day
    return {"to_goal": left + 1, "to_goal_mid": left + 15, "near_holiday": near >= 2}


def livestock(args) -> tuple[pd.DataFrame, dict]:
    from farmprice.model import livestock as ls

    base = pd.read_parquet(args.r4 / "base_monthly.parquet")
    panel, rows, box = ls.build_panel(args.data_dir), [], {}
    for item in LIVESTOCK:
        official = ls.log_prices(panel, item, "wholesale")
        d = leveled(daily(args, item), official, item)
        box[item], prices = (d, official), Prices(d.x, d.heads, d.era)
        b = {(r.cut, r.month): r for r in base[base.series == item].itertuples()}
        for month in pd.period_range(d.index[0], d.index[-1], freq="M"):
            cut = str(month - 1)
            if (cut, str(month)) not in b:
                continue
            path = {k: b[cut, str(month + k)] for k in (0, *AHEAD) if (cut, str(month + k)) in b}
            for on in range(1, month.days_in_month + 1):
                day = month.to_timestamp() + pd.Timedelta(days=on - 1)
                if day > d.index[-1] + pd.Timedelta(days=7) or 0 not in path:
                    continue
                sig = prices.at(day, left_after(day)) or {"era": ""}
                for k in AHEAD:
                    if k in path:
                        rows.append({"item": item, "month": str(month), "on": on, "k": k, "goal": str(month + k), "oper": path[k].oper, "oper_now": path[0].oper,
                                     "month_last": path[k].last, "season": path[k].supply_only, "normal": path[k].normal, "actual": official.get(month + k, np.nan), **sig, **calendar(day)})
    t = pd.DataFrame(rows)
    t["definition"] = ["" if not e else "A" if same_definition(e, i) else "B" for e, i in zip(t.era, t["item"])]
    return t, box


def crops(args) -> pd.DataFrame:
    """농산물은 조사일마다의 운영 예측과 4차 stack(short.parquet)을 달력 날짜로 편다. 품종이 바뀌는 달은 4차처럼 뺀다."""
    import official as O
    import oper4

    s4, table = pd.read_parquet(args.r4 / "short.parquet"), pd.read_parquet(args.r4 / "oper4.parquet")
    base = pd.read_parquet(args.r4 / "base_monthly.parquet").set_index(["series", "cut", "month"])[["normal", "last_year"]].to_dict("index")
    truth, rows = O.official(args.data_dir), []
    for item in CROPS:
        raw = RAW[item]
        x = np.log(O.series(args.data_dir, raw)[O.group_of(raw, 1)]).dropna()
        now, prices = oper4.by_date(table, raw, 0, x.index).oper.to_dict(), Prices(x)
        by_k = {k: s4[(s4["item"] == raw) & (s4.target == t)].set_index("date")[["oper", "stack", "ridge"]].to_dict("index") for k, t in zip(AHEAD, ("next_calendar_month", "month_2", "month_3"))}
        for month in pd.period_range("2013-01", x.index[-1], freq="M"):
            if O.group_of(raw, month.month) != O.group_of(raw, 1):
                continue
            for on in range(1, month.days_in_month + 1):
                day = month.to_timestamp() + pd.Timedelta(days=on - 1)
                if day > x.index[-1] + pd.Timedelta(days=7):
                    continue
                sig = prices.at(day, left_after(day))
                if sig is None:
                    continue
                for k in AHEAD:
                    if O.group_of(raw, (month + k).month) != O.group_of(raw, 1) or sig["date"] not in by_k[k]:
                        continue
                    r, key = by_k[k][sig["date"]], (item, str(month - 1), str(month + k))
                    if not np.isfinite(r["oper"]):
                        continue
                    rows.append({"item": item, "month": str(month), "on": on, "k": k, "goal": str(month + k), "definition": "A", "oper": r["oper"], "stack": r["stack"], "ridge": r["ridge"],
                                 "oper_now": now.get(sig["date"], np.nan), "month_last": truth[raw].get(month - 1, np.nan), "season": base.get(key, {}).get("last_year", np.nan),
                                 "normal": base.get(key, {}).get("normal", np.nan), "actual": truth[raw].get(month + k, np.nan), **sig, **calendar(day)})
    return pd.DataFrame(rows)


def ai_inputs(t: pd.DataFrame, box: dict) -> pd.DataFrame:
    g = t[(t["item"] == "pork") & (t.k == 1) & t.whole.notna()].drop_duplicates(["month", "date"])
    s, rows = box["pork"][1], []
    for r in g.itertuples():
        past = s[s.index < pd.Period(r.month, freq="M")]
        if len(past) >= 35:
            rows.append({"month": r.month, "date": r.date, "history": np.append(np.exp(past.to_numpy()), np.exp(r.whole)).astype(np.float32)})
    return pd.DataFrame(rows)


def reanchor(t: pd.DataFrame, box: dict, ai: pd.DataFrame) -> pd.Series:
    """당월 어림(whole)을 마지막 확정 월로 넣어 운영 식을 다시 돌린 값(M13)."""
    from farmprice.model import livestock as ls

    ai, out = ai.set_index(["month", "date"]), pd.Series(np.nan, t.index)
    for (item, month, date), g in t[t["item"].isin(LIVESTOCK) & t.whole.notna()].groupby(["item", "month", "date"]):
        m = pd.Period(month, freq="M")
        s = box[item][1]
        s = pd.concat([s[s.index < m], pd.Series({m: g.whole.iloc[0]})])
        try:
            p = ls.predict(s, item, m, m + max(AHEAD)).log_price.to_numpy()
        except ValueError:
            continue
        v = p[g.k.to_numpy() - 1]
        if item == "pork":
            if (month, date) not in ai.index:
                continue
            v = (v + ai.loc[(month, date), [f"h{k}" for k in g.k]].to_numpy(float)) / 2
        out[g.index] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["inputs", "ai", "build"])
    parser.add_argument("--out", type=Path, required=True)
    for name in ("data-dir", "new", "kmta", "r4", "week"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    tag = "holdout" if args.week else "main"
    draft, asked, answered = (args.out / f"{n}_{tag}.parquet" for n in ("draft", "ai_inputs", "ai"))
    if args.step == "ai":
        from fm import chronos2

        for f in sorted(args.out.glob("ai_inputs_*.parquet")):
            to = args.out / f.name.replace("ai_inputs", "ai")
            if not to.exists():
                q = pd.read_parquet(f)
                v = np.log(chronos2([np.asarray(x, np.float32) for x in q.history]))[:, :3]
                q.drop(columns="history").join(pd.DataFrame(v, columns=["h1", "h2", "h3"])).to_parquet(to, index=False)
        return
    t, box = livestock(args)
    if args.step == "inputs":
        ai_inputs(t, box).to_parquet(asked, index=False)
        return
    t["reanchor"] = reanchor(t, box, pd.read_parquet(answered))
    t = pd.concat([t, crops(args)], ignore_index=True) if not args.week else t.assign(stack=np.nan, ridge=np.nan)
    t["known_at"] = known_at(pd.PeriodIndex(t.goal, freq="M"))
    t["origin"] = pd.PeriodIndex(t.month, freq="M").to_timestamp() + pd.to_timedelta(t.on - 1, unit="D")
    t.to_parquet(args.out / f"frame_{tag}.parquet", index=False)
    draft.unlink(missing_ok=True)
    print(t[t.k == 1].groupby("item").agg(rows=("on", "size"), goals=("goal", "nunique"), first=("goal", "min"), last=("goal", "max")))


if __name__ == "__main__":
    main()
