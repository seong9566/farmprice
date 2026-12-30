"""기간끼리 맞춘 예측(path12). 10차가 따로 낸 1·3·7·14·30·37·45일 뒤 예측을 하나의 경로로 이어 목표 기간을 다시 계산하고, 직접 예측과 평균한다.

    python scripts/research/r12/path12.py      # r12/path12.parquet: key, date, target, now, y, known, a10(직접), path(경로), path12(평균)

미래 값을 쓰지 않는다. 재료는 10차의 표본 밖 예측(pred10)뿐이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common12 import KNOT, OUT, W


def interp(v: np.ndarray, hs: np.ndarray, h: np.ndarray) -> np.ndarray:
    """v: 줄 × 매듭(지금 대비 로그 변화, 첫 칸은 0). h: 줄마다 다른 날수."""
    j = np.clip(np.searchsorted(hs, h, side="left"), 1, len(hs) - 1)
    a, b = hs[j - 1], hs[j]
    w = np.clip((h - a) / (b - a), 0, 1)
    r = np.arange(len(v))
    return v[r, j - 1] * (1 - w) + v[r, j] * w


def build() -> pd.DataFrame:
    e = pd.read_parquet(W / "r10/pred10.parquet", columns=["key", "date", "target", "now", "y", "known", "g10"])
    p = e.pivot(index=["key", "date"], columns="target", values="g10")
    hs = np.array([0, *KNOT.values()], float)
    v = np.column_stack([np.zeros(len(p)), p[list(KNOT)].to_numpy(float)])
    date = pd.DatetimeIndex(p.index.get_level_values("date"))
    left = (date.days_in_month - date.day).to_numpy()
    nxt = (date + pd.offsets.MonthBegin(1)).days_in_month.to_numpy()
    out = {}
    for t, (a, b) in {"d7": (3, 14), "d14": (7, 30), "d30": (14, 37)}.items():  # 자기 매듭을 뺀 양옆에서 이은 값
        h = KNOT[t]
        out[t] = p[f"d{a}"] + (h - a) / (b - a) * (p[f"d{b}"] - p[f"d{a}"])
    for t, n in (("a7", 7), ("a30", 30)):
        out[t] = pd.Series(np.log(np.mean([np.exp(interp(v, hs, np.full(len(v), float(j)))) for j in range(1, n + 1)], axis=0)), p.index)
    s, c = np.zeros(len(v)), np.zeros(len(v))
    for j in range(1, 32):  # 다음 달의 날마다. 45일을 넘는 날은 경로에 없으므로 뺀다
        h = left + j
        ok = (j <= nxt) & (h <= 45)
        s += np.where(ok, np.exp(interp(v, hs, np.minimum(h, 45).astype(float))), 0)
        c += ok
    out["m1"] = pd.Series(np.where(c >= 0.5 * nxt, np.log(s / np.maximum(c, 1)), np.nan), p.index)
    q = pd.concat([x.rename("path").reset_index().assign(target=t) for t, x in out.items()])
    r = e[e.target.isin(out)].merge(q, on=["key", "date", "target"], how="left").rename(columns={"g10": "a10"})
    r["path"] = r.path.fillna(r.a10)
    r["path12"] = (r.a10 + r.path) / 2
    return r


if __name__ == "__main__":
    r = build()
    r.to_parquet(OUT / "path12.parquet")
    print(r.shape, r.groupby("target").path12.apply(lambda s: s.notna().mean()).to_dict())
