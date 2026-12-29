"""10차 경제적 가치. **모두 가상 계산이며 실거래가 아니다.** 도매가·경락가·부분육 도매가에 그대로 사고판다고 가정한다.

    python scripts/research/r10/econ10.py --w <작업 폴더> --until 2026-11    # econ10.csv

사용자 여섯: 정육점, 음식점, 소매점(두 주 치를 미리 살지), 유통업체(30일 미리 사 둘지), 농산물 농가(30일 미뤄 팔지), 축산 농가(출하를 7일 미룰지).
예측 규칙: 예상 변화가 비용보다 크면 행동. 신중한 규칙(sure): 50% 범위의 아래 끝까지 비용보다 클 때만 행동(과거 달의 분위수로 만든 범위).
정육점의 돼지 부위는 두 가정(살 때 이번 주 값을 안다/모른다)을 나란히 싣는다.
비교 상대: 예측을 쓰지 않는 규칙(그대로, 계절, 최근 평균보다 쌀 때, 늘 미리) 가운데 정답을 본 뒤 가장 나았던 것. 비용은 낮음(0.5배)·보통·높음(2배).
유통업체와 농가의 30일 저장은 같은 식이라 한 번만 센다. 정육점은 돼지 다섯 부위의 주간 도매가로도 따로 센다(cut10의 월요일 예측).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r9"), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
from econ8 import GROUP, buyer
from econ9 import FEED, MONTH, SCALE, USERS, WEEK, hold
from score7 import block_ci

GIVEN = {"meat": "보관·냉장 1%/주", "store": "보관·감모 0.6%/주, 30일 2.5%", "semi": "감모 3%/주", "fresh": "감모 10%/주"}


def two(g: pd.DataFrame, cost: float) -> dict:
    """buyer를 두 번: 예측 규칙과 신중한 규칙(범위의 아래 끝)."""
    a = buyer(g.assign(now_abs=g.now, g8=g.p), cost)
    b = buyer(g.assign(now_abs=g.now, g8=g.lo50), cost)
    r = lambda x, k: x[k]
    return {"n": a["weeks"], "best_plain": a["best_no_forecast"], "plain_pct": a[f"save_{a['best_no_forecast']}_pct"], "forecast_pct": r(a, "save_forecast_pct"), "sure_pct": r(b, "save_forecast_pct"), "oracle_pct": a["save_oracle_pct"], "acted_pct": a["use_forecast_pct"],
            "extra_pp": a["extra_vs_best_pp"], "ci_low": a["extra_ci_low"], "ci_high": a["extra_ci_high"], "sure_extra_pp": b["extra_vs_best_pp"], "sure_ci_low": b["extra_ci_low"], "sure_ci_high": b["extra_ci_high"]}


def keep(g: pd.DataFrame, cost: float) -> dict:
    a, b = hold(g.assign(r9=g.p), cost), hold(g.assign(r9=g.lo50), cost)
    return {"n": a["n"], "best_plain": a["best_plain"], "plain_pct": a["plain_pct"], "forecast_pct": a["forecast_pct"], "split_pct": a["split_pct"], "sure_pct": b["forecast_pct"], "oracle_pct": a["oracle_pct"], "acted_pct": a["acted_pct"], "extra_pp": a["forecast_extra_pp"], "ci_low": a["forecast_ci_low"], "ci_high": a["forecast_ci_high"],
            "sure_extra_pp": b["forecast_extra_pp"], "sure_ci_low": b["forecast_ci_low"], "sure_ci_high": b["forecast_ci_high"], "worst_month_pct": a["worst_month_pct"]}


def cuts(w: Path, until: str) -> pd.DataFrame:
    """정육점의 돼지 부위 매입: 월요일마다 다음 주 치까지 살지. 지금 값(last)도 9일 지난 공표값이라는 점이 그대로 들어간다."""
    r = pd.read_parquet(w / f"r10/cut10_{until}.parquet")
    r = r[(r.target == "w7") & (r.date.dt.day_of_week == 0) & (r.date >= "2022-01-01")].dropna(subset=["actual"])
    s = pd.read_csv(w / "r10/parts.csv", dtype={"grade": str})
    s = s[(s.species == "pork") & (s.freq == "W")].drop_duplicates(["part", "start"], keep="last")
    now = np.log(s.assign(d=pd.to_datetime(s.start)).pivot(index="d", columns="part", values="won"))
    rows = []
    for level, mult in SCALE.items():
        cost = WEEK["meat"] * mult
        for part, g in r.groupby("part"):
            g = g.sort_values("date")
            cur = now[part].reindex(g.date).to_numpy()  # 이번 주 실제 도매가(살 때 내는 값)
            y = g.actual.to_numpy() - cur
            for user, base in (("정육점(돼지 부위)", cur), ("정육점(돼지 부위, 이번 주 값을 모를 때)", g["last"].to_numpy())):
                p = g.c10.to_numpy() - base  # 앞: 살 때 이번 주 값을 안다. 뒤: 아는 것은 9일 지난 공표값뿐(이득은 이번 주 값에서 잰다)
                ok = np.isfinite(y) & np.isfinite(p)
                if ok.sum() < 80:
                    continue
                err = pd.Series((y - p)[ok]).shift(2 if base is cur else 4).rolling(104, min_periods=26).quantile(0.25)  # 그때 이미 아는 지난 주들의 25% 분위(공표값만 알 때는 더 늦다)
                lo = np.where(err.notna(), p[ok] + err.to_numpy(), -1.0)
                q = pd.DataFrame({"date": g.date.to_numpy()[ok], "y": y[ok], "p": p[ok], "now": cur[ok], "season_full": g.sea.to_numpy()[ok], "ma30": (-g.mom).to_numpy()[ok], "lo50": lo})
                rows.append({"user": user, "decision": "한 주 치를 살지 두 주 치를 살지", "key": part, "ko": part, "cost_level": level, "cost_pct": cost * 100, **two(q, cost)})
    return pd.DataFrame(rows)


def run(w: Path, until: str) -> pd.DataFrame:
    b = pd.read_parquet(w / "r10/bands10.parquet", columns=["key", "date", "y", "p", "now", "lo50", "target", "space", "known"])
    b = b[(b.space == "pool") & b.target.isin(["D7", "D30"]) & (b.date >= "2022-01-01") & (b.date <= pd.Period(until, "M").end_time)]
    e = pd.concat([pd.read_parquet(w / f"r10/walk/{t}.parquet", columns=["key", "date", "season_full", "ma30"]).assign(target=t.upper()) for t in ("d7", "d30")])
    b = b.merge(e, on=["key", "date", "target"], how="left")
    ko = pd.read_csv(w / "base/series_meta.csv").set_index("key").ko
    rows = []
    for level, mult in SCALE.items():
        for user, groups in USERS.items():
            for grp in groups:
                for key in GROUP[grp]:
                    g = b[(b.key == key) & (b.target == "D7")]
                    if len(g) >= 200:
                        rows.append({"user": user, "decision": "한 주 치를 살지 두 주 치를 살지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": WEEK[grp] * mult * 100, **two(g, WEEK[grp] * mult)})
        for key in GROUP["store"]:
            g = b[(b.key == key) & (b.target == "D30")]
            if len(g) >= 200:
                rows.append({"user": "농산물 농가·유통업체", "decision": "30일 저장(농가는 미뤄 팔기, 유통업체는 미리 사 두기)", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": MONTH * mult * 100, **keep(g, MONTH * mult)})
        for key in GROUP["meat"]:
            rows.append({"user": "축산 농가", "decision": "출하를 7일 미룰지", "key": key, "ko": ko[key], "cost_level": level, "cost_pct": FEED * mult * 100, **keep(b[(b.key == key) & (b.target == "D7")], FEED * mult)})
    return pd.concat([pd.DataFrame(rows), cuts(w, until)], ignore_index=True)


def alarms(w: Path) -> pd.DataFrame:
    """급등 경보의 값: 7일 급등 확률이 0.3을 넘은 날에만 한 주 치를 앞당겨 샀을 때의 이득(비용 보통)과, 늘 앞당겼을 때."""
    d = pd.read_parquet(w / "r10/risk/d7.parquet")
    d = d[(d.date >= "2022-01-01") & d.y.notna()]
    grp = {k: g for g, ks in GROUP.items() for k in ks}
    rows = []
    for key, g in d[d.key.isin(grp)].groupby("key"):
        c = WEEK[grp[key]]
        gain = (np.expm1(g.y) - c) * 100
        hot = g.p_up >= 0.3
        lo, hi = block_ci(g.date.dt.to_period("M").astype(str).to_numpy(), np.where(hot, gain, 0.0)) if hot.any() else (np.nan, np.nan)
        rows.append({"key": key, "n": len(g), "alarms": int(hot.sum()), "gain_per_alarm_pct": gain[hot].mean() if hot.any() else np.nan, "loss_alarms_pct": (gain[hot] < 0).mean() * 100 if hot.any() else np.nan, "gain_per_day_pct": np.where(hot, gain, 0).mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=Path, required=True)
    ap.add_argument("--until", default="2026-11")
    a = ap.parse_args()
    t = run(a.w, a.until)
    t.round(4).to_csv(a.w / "r10/econ10.csv", index=False)
    al = alarms(a.w)
    al.round(4).to_csv(a.w / "r10/econ10_alarm.csv", index=False)
    print(t[t.cost_level == "보통"][["user", "ko", "n", "best_plain", "plain_pct", "forecast_pct", "sure_pct", "oracle_pct", "extra_pp", "ci_low", "ci_high", "sure_extra_pp", "sure_ci_low", "sure_ci_high"]].round(2).to_string())
    print(al.round(2).to_string())
