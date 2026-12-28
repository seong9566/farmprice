"""8차 7.1절: 7차의 한계 공식 1 − (목표 MAPE / 현재 가격 MAPE)² 의 검토와 오차 나누기.

    python scripts/research/r8/limit8.py --out out/r8 --kamis <폴더>      # limit_formula.csv, limit_noise.csv, limit_sim.csv

1. 공식의 전제: 예측 오차의 분포 모양이 가격 변화의 분포 모양과 같다(그러면 MAPE는 표준편차에 비례하고 공식이 정확하다).
   실제 모델(g8)에서 '분산으로 잰 설명 몫'(1 − Var(오차)/Var(변화))과 '공식이 MAPE 비로 거꾸로 계산한 몫'을 나란히 놓아 전제가 맞는지 본다.
2. 모양이 다를 때의 어긋남을 모의로 보인다: 변화 = 예측 가능한 부분 + 충격. 충격이 드물고 큰 경우(급등락)와 고르게 작은 경우.
3. 조사 표본 잡음: 도시마다 가격 변화가 엇갈리는 정도로 5개 도시 평균의 표본 잡음을 어림한다(이 부분은 어떤 예측으로도 줄지 않는다).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import series8 as S8

HEAD = ("2022-01-01", "2026-11-30")
SPAN = {"d7": 7, "d30": 30}


def formula(out: Path) -> pd.DataFrame:
    p = pd.read_parquet(out / "pred8.parquet")
    p = p[(p.date >= HEAD[0]) & (p.date <= HEAD[1]) & p.y.notna() & p.g8.notna() & p.target.isin(["d7", "d30", "m1", "m3", "m6"])]
    rows = []
    for (key, t), g in p.groupby(["key", "target"]):
        if len(g) < 200:
            continue
        y, e = g.y.to_numpy(), (g.y - g.g8).to_numpy()
        m_now, m_mod = np.abs(np.expm1(y)).mean(), np.abs(np.expm1(-e)).mean()
        k = lambda v: ((v - v.mean()) ** 4).mean() / v.var() ** 2  # noqa: E731
        rows.append({"key": key, "target": t, "n": len(g), "mape_now": m_now * 100, "mape_g8": m_mod * 100,
                     "share_by_variance": 1 - (e ** 2).mean() / (y ** 2).mean(), "share_by_formula": 1 - (m_mod / m_now) ** 2,
                     "abs_over_sd_change": np.abs(y).mean() / np.sqrt((y ** 2).mean()), "abs_over_sd_error": np.abs(e).mean() / np.sqrt((e ** 2).mean()),
                     "kurtosis_change": k(y), "kurtosis_error": k(e), "top10_share_of_abs_change": np.sort(np.abs(y))[-len(y) // 10:].sum() / np.abs(y).sum()})
    return pd.DataFrame(rows)


def simulate() -> pd.DataFrame:
    """같은 '분산 설명 몫' 50%라도 무엇을 맞히느냐에 따라 MAPE 감소가 달라진다."""
    r, n, rows = np.random.default_rng(8), 400_000, []
    calm = r.normal(0, 0.03, n)
    jump = np.where(r.random(n) < 0.08, r.normal(0, 0.20, n), 0.0)
    y = calm + jump
    for name, known in (("고른 부분을 절반 맞힘(모양 유지)", y * (1 - np.sqrt(0.5))), ("평온한 움직임만 맞힘", calm), ("급등락만 맞힘", jump)):
        e = y - known
        share = 1 - e.var() / y.var()
        rows.append({"case": name, "share_by_variance": share, "mape_ratio": np.abs(e).mean() / np.abs(y).mean(), "share_by_formula": 1 - (np.abs(e).mean() / np.abs(y).mean()) ** 2})
    return pd.DataFrame(rows)


def noise(kamis: Path) -> pd.DataFrame:
    """도시별 h일 변화가 평균 변화에서 벗어난 정도(표준편차) ÷ √도시 수 = 5개 도시 평균의 표본 잡음. 정규 가정으로 MAPE(%)로 바꾼다."""
    d, rows = S8.load(kamis), []
    d = d[(d.date >= HEAD[0]) & (d.date <= HEAD[1])]
    for key, (item, ko, names, cat, kind) in S8.S.items():
        grade = "상품" if key == "citrus_old" else S8.TOP.get(item, "상품")
        city = np.log(S8.city_table(d, item, names, grade)).dropna(how="all")
        city = city.loc[:, city.notna().mean() >= 0.8]
        if city.shape[1] < 3 or len(city) < 200:
            continue
        r = {"key": key, "ko": ko, "cities": city.shape[1]}
        for h in (7, 30):
            chg = city - city.shift(freq=f"{h}D").reindex(city.index)
            dev = chg.sub(chg.mean(axis=1), axis=0)
            sd = np.sqrt((dev ** 2).stack().mean() * city.shape[1] / (city.shape[1] - 1))
            r[f"city_sd_{h}d_pct"] = sd * 100
            r[f"index_noise_mape_{h}d"] = sd / np.sqrt(city.shape[1]) * np.sqrt(2 / np.pi) * 100
        lvl = city.sub(city.mean(axis=1), axis=0)
        r["level_spread_pct"] = np.sqrt((lvl ** 2).stack().mean()) * 100
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kamis", type=Path, required=True)
    a = ap.parse_args()
    f, s, n = formula(a.out), simulate(), noise(a.kamis)
    f.round(4).to_csv(a.out / "limit_formula.csv", index=False)
    s.round(4).to_csv(a.out / "limit_sim.csv", index=False)
    n.round(3).to_csv(a.out / "limit_noise.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(s.round(3).to_string())
    print(f.groupby("target")[["share_by_variance", "share_by_formula", "abs_over_sd_change", "abs_over_sd_error", "kurtosis_change", "top10_share_of_abs_change"]].median().round(3).to_string())
    print(n.round(2).head(60).to_string())
