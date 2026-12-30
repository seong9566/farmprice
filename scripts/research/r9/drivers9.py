"""9차 품목별 가격 형성 설명(서술, 사후 분석): 무엇이 앞서 움직이나, 오를 때와 내릴 때가 다른가, 언제 크게 틀리나.

    python scripts/research/r9/drivers9.py --work out/r9    # drivers.csv(품목 × 대상 × 신호), item_profile.csv, item_bad_month.csv

신호는 기준일에 알 수 있던 값이고, 정답은 그 뒤의 로그 변화다. 관계가 있다는 뜻이지 원인이라는 증명이 아니다.
정답 달을 묶음으로 한 부트스트랩 90% 구간이 0을 벗어나고, 앞 절반(~2021)과 뒤 절반(2022~)에서 부호가 같은 것만 '안정'으로 적는다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r8"), str(HERE.parent / "r7")]
import model9 as N
from score9 import NAME, SPAN, ape

SIGNAL = {"U": "작년까지의 계절 변화", "vs_ma7": "최근 7일 평균보다 비쌈", "vs_ma30": "최근 30일 평균보다 비쌈", "chg7": "지난 7일 상승", "yoy": "지난해보다 비쌈", "norm_dev": "평년보다 비쌈", "au_gap7": "경매가가 조사가보다 앞서 오름",
          "vo_yoy28": "반입 물량이 지난해보다 많음", "vo_trend": "반입 물량이 늘고 있음", "vo_price_gap7": "정산가가 조사가보다 앞서 오름", "vo_fc_w": "앞으로 7일 반입 예측이 많음", "vo_fc_m": "다음 달 반입 예측이 많음",
          "kr_ship_t": "월보 출하 전망이 많음", "kr_imp_t": "월보 가격 전망이 지금보다 높음", "fm_t": "시계열 AI가 오른다고 봄"}


def rho_ci(x: pd.Series, y: pd.Series, block: pd.Series) -> tuple[float, float, float]:
    d = pd.DataFrame({"x": x.rank(pct=True) - 0.5, "y": y.rank(pct=True) - 0.5, "b": block.to_numpy()}, index=x.index)
    s = d.assign(xy=d.x * d.y, xx=d.x**2, yy=d.y**2).groupby("b")[["xy", "xx", "yy"]].sum().to_numpy()
    at = np.random.default_rng(9).integers(0, len(s), (1000, len(s)))
    t = s[at].sum(axis=1)
    r = t[:, 0] / np.sqrt(t[:, 1] * t[:, 2])
    a = s.sum(axis=0)
    return a[0] / np.sqrt(a[1] * a[2]), np.quantile(r, 0.05), np.quantile(r, 0.95)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    f = pd.read_parquet(a.work / "frame9.parquet")
    p = pd.read_parquet(a.work / "pred9.parquet", columns=["key", "date", "target", "now", "y", "r9"])
    rows, prof, bad = [], [], []
    for t in ("d7", "d30", "m1"):
        d = N.table(f, t)
        d = d[(d.date >= "2018-07-01") & d.y.notna()].merge(p[p.target == t][["key", "date", "r9"]], on=["key", "date"], how="left")
        d["block"] = ((d.date + pd.Timedelta(days=SPAN[t])).dt.to_period("M") if t in SPAN else d.date.dt.to_period("M") + 1).astype(str)
        for key, g in d.groupby("key"):
            if g.block.nunique() < 18:
                continue
            for c, ko in SIGNAL.items():
                q = g[g[c].notna()]
                if len(q) < 200 or q[c].nunique() < 5 or q.block.nunique() < 12:
                    continue
                r, lo, hi = rho_ci(q[c], q.y, q.block)
                half = [h[c].corr(h.y, method="spearman") for h in (q[q.block < "2022-01"], q[q.block >= "2022-01"]) if len(h) > 60]
                rows.append({"key": key, "target": NAME[t], "signal": c, "signal_ko": ko, "n": len(q), "blocks": q.block.nunique(), "rho": r, "ci_low": lo, "ci_high": hi, "rho_early": half[0] if len(half) == 2 else np.nan,
                             "rho_late": half[-1] if half else np.nan, "stable": bool(lo * hi > 0 and len(half) == 2 and np.sign(half[0]) == np.sign(half[1]) == np.sign(r))})
            h = g[(g.block >= "2022-01") & (g.block <= "2026-11") & g.r9.notna()]
            if len(h) < 60:
                continue
            e, up = ape(h.r9, h.y), h.y.to_numpy() > 0
            month = pd.Series(e, h.index).groupby(h.block.str[5:]).mean()
            rough = h.vs_ma30.abs() > h.vs_ma30.abs().quantile(0.8)
            prof.append({"key": key, "target": NAME[t], "n": len(h), "mape": e.mean(), "mape_when_rose": e[up].mean(), "mape_when_fell": e[~up].mean(), "share_rose": up.mean() * 100, "mean_rise_pct": np.expm1(h.y[up]).mean() * 100,
                         "mean_fall_pct": np.expm1(h.y[~up]).mean() * 100, "bias_pct": np.expm1((h.r9 - h.y).median()) * 100, "mape_after_big_move": e[rough].mean(), "mape_calm": e[~rough].mean(), "worst_month": month.idxmax(),
                         "worst_month_mape": month.max(), "best_month": month.idxmin(), "best_month_mape": month.min()})
            bad += [{"key": key, "target": NAME[t], "month": m, "mape": v} for m, v in month.items()]
    pd.DataFrame(rows).round(3).to_csv(a.work / "drivers.csv", index=False)
    pd.DataFrame(prof).round(2).to_csv(a.work / "item_profile.csv", index=False)
    pd.DataFrame(bad).round(2).to_csv(a.work / "item_bad_month.csv", index=False)
    print(pd.DataFrame(rows).query("stable").groupby(["target", "signal_ko"]).size().unstack(0).to_string())
