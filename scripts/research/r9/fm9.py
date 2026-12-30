"""일별 가격만 준 시계열 AI(Chronos-2, 다시 배우지 않음)의 앞 95영업일 중앙값 경로. 신규 품목에는 처음 시험한다.

    python scripts/research/r9/fm9.py inputs --series out/series8.parquet --out out
    (torch·chronos-forecasting 환경) HF_HUB_DISABLE_XET=1 python scripts/research/r9/fm9.py run --out out

기준일은 화요일과 매달 10·23일, 말일의 마지막 조사일만 계산하고, 그 사이 날은 frame 쪽에서 가장 가까운 앞 경로를 그날 값에 맞춰 옮겨 쓴다.
사전학습 자료에 이 공개 가격이 들어 있었는지는 알 수 없다.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT, STEPS, FIRST = 512, 95, "2016-01-01"
KEYS = ["onion", "clove", "apple_rep", "pear_rep", "beef", "pork", "baechu", "radish", "yangbaechu", "carrot", "lettuce_red", "spinach", "daepa", "jjokpa", "cucumber_dadagi", "aehobak", "tomato", "cherry",
        "pepper_green", "paprika", "strawberry", "watermelon", "chamoe", "citrus", "grape", "peach", "persimmon", "potato", "sweetpotato", "rice"]


def inputs(series: Path, out: Path) -> None:
    s = pd.read_parquet(series)
    keys, dates, rows = [], [], []
    for key in KEYS:
        x = s[s.key == key].set_index("date").x
        x = x[x.index.dayofweek < 5]
        grid = x.reindex(pd.bdate_range(x.index[0], x.index[-1])).ffill(limit=5)
        on = pd.Series(x.index, index=x.index)
        pick = on[on.dt.dayofweek.isin([1])]
        m = on.dt.to_period("M")
        marks = [on[on.dt.day <= d].groupby(m[on.dt.day <= d]).max() for d in (10, 23, 31)]
        days = pd.DatetimeIndex(sorted(set(pick) | {d for q in marks for d in q}))
        for d in days[days >= FIRST]:
            v = grid[:d].to_numpy()[-CONTEXT:]
            if np.isfinite(v).sum() >= 200:
                keys.append(key)
                dates.append(str(d.date()))
                rows.append(np.concatenate([np.full(CONTEXT - len(v), np.nan), np.exp(v)]).astype(np.float32))
    np.savez_compressed(out / "fm9_inputs.npz", key=keys, date=dates, x=np.stack(rows))
    print(len(keys))


def run(out: Path) -> None:
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(4)
    z = np.load(out / "fm9_inputs.npz")
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    x, got, t0 = z["x"], [], time.time()
    for i in range(0, len(x), 128):
        q, _ = pipe.predict_quantiles([r[np.argmax(np.isfinite(r)):] for r in x[i:i + 128]], prediction_length=STEPS, cross_learning=False, quantile_levels=[0.5])  # 켜면 한 묶음의 다른 시점(미래)을 본다
        got += [np.asarray(a).reshape(STEPS, -1)[:, 0] for a in q]
        if i % 2560 == 0:
            print(i, len(x), round(time.time() - t0), flush=True)
    last = np.array([r[np.isfinite(r)][-1] for r in x])[:, None]
    d = pd.DataFrame(np.log(np.maximum(np.stack(got), 1.0) / last).astype(np.float32), columns=[f"c{j}" for j in range(1, STEPS + 1)])
    d.insert(0, "date", z["date"])
    d.insert(0, "key", z["key"])
    d.to_parquet(out / "fm9.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("inputs", "run"))
    ap.add_argument("--series", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    inputs(a.series, a.out) if a.step == "inputs" else run(a.out)
