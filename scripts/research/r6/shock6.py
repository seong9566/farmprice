"""R6-SHOCK: 일별 경락가의 이탈을 오래가는 충격과 잠깐의 충격으로 나눠 앞으로의 달에 옮긴다(돼지·한우).

    python scripts/research/r6/shock6.py --data-dir data --new dl --kmta data/raw/kmta_daily --r4 <4차 결과> --out out/r6    # 약 1분
    … --week <daily.csv>이면 빈 구간까지 잇고 shock_holdout.parquet을 만든다

y_d = log(가격) - 계절(지난달까지의 5년) - 지난달 공식 수준 = c + u_d + v_d + 잡음. u는 천천히 사라지는 AR(1), v는 빨리 사라지는 AR(1), 잡음의 분산은
마릿수에 반비례한다. 5차 칼만은 달마다 하나의 AR(1)을 당월 누적 평균으로 본 것이고, 여기서는 하루마다 두 충격을 가른다.
모수는 해마다 1월에 그 전 다섯 해로만 최대우도로 구하고, 상태는 기준일까지만 거른다. 예측 = 운영 + shift.
shift = (지금 상태로 본 목표 달) - (지난달 평균 수준에서 출발했다고 본 목표 달). 운영 식이 이미 지난달 수준과 그 평균 회귀를 담으므로 새 정보만 옮긴다.
주 후보는 shock2(RESEARCH_PLAN_R6.md 3.B). numba가 필요하다.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / n) for n in ("r5", "r4", "r3", "r2"))]
import frame6 as F

WINDOW, NU = 500, 4.0  # 상태를 거를 때 되짚는 거래일 수, Student-t 자유도
KINDS = {"shock2": (0.99, 0.7), "shock2_t": (0.99, 0.7), "local_level": (1.0, 0.0), "mean_revert": (0.98, 0.0), "local_trend": (1.0, 1.0), "damped_trend": (1.0, 0.9)}


@njit(cache=True)
def kalman(y, gap, noise, f1, f2, q1, q2, r, trend, student):
    """2차원 상태를 앞으로만 거른다. trend면 둘째 상태가 기울기다. 돌려주는 값: 로그우도, 마지막까지의 상태."""
    a0, a1, p00, p01, p11, ll = 0.0, 0.0, 0.05, 0.0, 0.002 if not trend else 1e-5, 0.0
    states = np.empty((len(y), 2))
    for i in range(len(y)):
        for _ in range(gap[i]):
            if trend:
                a0, a1 = a0 + f2 * a1, f2 * a1
                n00 = p00 + 2 * f2 * p01 + f2 * f2 * p11 + q1
                p01, p11 = f2 * p01 + f2 * f2 * p11, f2 * f2 * p11 + q2
                p00 = n00
            else:
                a0, a1 = f1 * a0, f2 * a1
                p00, p01, p11 = f1 * f1 * p00 + q1, f1 * f2 * p01, f2 * f2 * p11 + q2
        z1 = 0.0 if trend else 1.0
        e = y[i] - a0 - z1 * a1
        m0, m1 = p00 + z1 * p01, p01 + z1 * p11
        rr = r * noise[i]
        s = m0 + z1 * m1 + rr
        if student:  # 튀는 날은 잡음이 컸다고 보고 덜 믿는다
            rr = rr * max(1.0, (NU + e * e / s) / (NU + 1))
            s = m0 + z1 * m1 + rr
        ll -= 0.5 * (np.log(s) + e * e / s)
        k0, k1 = m0 / s, m1 / s
        a0, a1 = a0 + k0 * e, a1 + k1 * e
        p00, p01, p11 = p00 - k0 * m0, p01 - k0 * m1, p11 - k1 * m1
        states[i, 0], states[i, 1] = a0, a1
    return ll, states


def unpack(v: np.ndarray, kind: str) -> tuple:
    """제약을 푼 모수. shock2는 반감기 순서(u가 v보다 오래감)를 식으로 못박는다."""
    sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    q1, q2, r = np.exp(np.clip(v[2:], -18, -2))
    if kind.startswith("shock2"):
        return 0.97 + 0.0299 * sig(v[0]), 0.95 * sig(v[1]), q1, q2, r
    if kind == "mean_revert":
        return 0.90 + 0.0999 * sig(v[0]), 0.0, q1, 0.0, r
    if kind == "local_level":
        return 1.0, 0.0, q1, 0.0, r
    return 1.0, (1.0 if kind == "local_trend" else 0.6 + 0.39 * sig(v[1])), q1, min(q2, 1e-5), r


def fit(y, gap, noise, kind: str) -> tuple:
    trend, student = kind.endswith("trend"), kind == "shock2_t"
    loss = lambda v: -kalman(y, gap, noise, *unpack(v, kind), trend, student)[0]
    best = min((minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-2, "fatol": 1e-2})
                for x0 in ([0.5, 1.0, -8.0, -8.0 if not trend else -14.0, -8.5], [-0.5, 0.0, -9.0, -7.0 if not trend else -12.0, -7.5])), key=lambda o: o.fun)
    return unpack(best.x, kind)


def seasonal_days(known: pd.Series, item: str, days: pd.DatetimeIndex) -> np.ndarray:
    """운영과 같은 월 계절값을 달 한가운데에 두고 날마다 이은 것."""
    from farmprice.model import livestock as ls

    s = ls.seasonal(known) * ls.SEASON_WEIGHT[item]
    m, f = days.month.to_numpy(), (days.day.to_numpy() - 0.5) / days.days_in_month.to_numpy() - 0.5
    here, side = s.reindex(m).to_numpy(), np.where(f >= 0, m % 12 + 1, (m - 2) % 12 + 1)
    return here + np.abs(f) * (s.reindex(side).to_numpy() - here)


def run(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    item, d, official = job
    gap_all = np.append(1, [np.busday_count(a, b) for a, b in zip(d.index[:-1].values.astype("datetime64[D]"), d.index[1:].values.astype("datetime64[D]"))])
    rel = (d.heads.rolling(60, min_periods=5).median() / d.heads).fillna(1.0).clip(0.2, 5).to_numpy()
    month, x = d.index.to_period("M"), d.x.to_numpy()
    gap_all = np.clip(gap_all, 1, 60).astype(np.int64)
    rows, params, theta, year_of = [], [], {}, None
    for m in pd.period_range(month[0] + 12, month[-1], freq="M"):
        known = official[official.index < m]
        if len(known) < 36 or m - 1 not in official.index:
            continue
        if m.year != year_of:  # 1월마다(또는 첫 달에) 앞선 다섯 해로 다시 구한다
            i = np.flatnonzero((month < pd.Period(year=m.year, month=1, freq="M")) & (month >= m - 60)) if m.month == 1 or theta == {} else np.array([])
            i = i if len(i) else np.flatnonzero((month < m) & (month >= m - 60))
            if len(i) >= 150:
                y = x[i] - seasonal_days(known, item, d.index[i])
                y = y - y.mean()
                theta = {k: fit(y, gap_all[i], rel[i], k) for k in KINDS}
                params += [{"item": item, "year": m.year, "kind": k, "phi_slow": v[0], "phi_fast": v[1], "q_slow": v[2], "q_fast": v[3], "noise": v[4], "days": len(i),
                            "half_life_slow": np.log(0.5) / np.log(v[0]) if v[0] < 1 else np.inf, "half_life_fast": np.log(0.5) / np.log(v[1]) if 0 < v[1] < 1 else np.nan} for k, v in theta.items()]
                year_of = m.year
        now = np.flatnonzero(month == m)
        if not theta or not len(now):
            continue
        use = np.arange(max(0, now[0] - WINDOW), now[-1] + 1)
        seas = seasonal_days(known, item, d.index[use])
        from farmprice.model import livestock as ls

        anchor = official[m - 1] - (ls.seasonal(known) * ls.SEASON_WEIGHT[item])[(m - 1).month]
        y = x[use] - seas - anchor
        center = y[use < now[0]].mean() if (use < now[0]).any() else 0.0  # 평균 회귀의 중심은 지난달까지의 창 평균
        for kind, v in theta.items():
            c = center if kind in ("shock2", "shock2_t", "mean_revert") else 0.0
            _, st = kalman(y - c, gap_all[use], rel[use], *v, kind.endswith("trend"), kind == "shock2_t")
            for j in now:
                a = st[j - use[0]]
                for k in F.AHEAD + (6,):
                    mid = (m + k).to_timestamp() + pd.Timedelta(days=14)
                    h = np.busday_count(d.index[j].date(), mid.date())
                    if kind.endswith("trend"):
                        f2 = v[1]
                        level = a[0] + a[1] * (h if f2 == 1 else f2 * (1 - f2**h) / (1 - f2))
                        parts = (level, 0.0)
                    else:
                        parts = (a[0] * v[0] ** h, a[1] * v[1] ** h)
                    whole = 0.0 if c == 0 else -c * v[0] ** np.busday_count(((m - 1).to_timestamp() + pd.Timedelta(days=14)).date(), mid.date())
                    rows.append((item, str(m), d.index[j], k, kind, sum(parts) - whole, a[0], a[1]))
    t = pd.DataFrame(rows, columns=["item", "month", "date", "k", "kind", "shift", "slow", "fast"])
    return t, pd.DataFrame(params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "new", "kmta", "r4", "week", "out"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    from farmprice.model import livestock as ls

    tag, panel = "holdout" if args.week else "main", ls.build_panel(args.data_dir)
    jobs = []
    for item in F.LIVESTOCK:
        official = ls.log_prices(panel, item, "wholesale")
        jobs.append((item, F.leveled(F.daily(args, item), official, item), official))
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(run, jobs))
    t = pd.concat([a for a, _ in done], ignore_index=True)
    wide = t.pivot(index=["item", "month", "date", "k"], columns="kind", values="shift").add_prefix("shift_")
    two = t[t.kind == "shock2"].set_index(["item", "month", "date", "k"])[["slow", "fast"]]
    wide.join(two).reset_index().to_parquet(args.out / f"shock_{tag}.parquet", index=False)
    pd.concat([b for _, b in done]).to_csv(args.out / f"shock_params_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
