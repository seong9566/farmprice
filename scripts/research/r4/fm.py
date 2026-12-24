"""R4-FM 1단계: 월 가격만 주고 시계열 기반 모델 셋의 예측을 만들어 둔다(다시 배우지 않음).

    python scripts/research/r4/fm.py --series out/monthly_series.parquet --out out/fm.parquet [--models chronos2 timesfm25 toto2]

torch, chronos-forecasting, timesfm(2.5 가중치), toto-2가 든 환경에서 돌린다. 세 모델의 가중치는 모두 Apache-2.0이다.
한 시점의 예측에는 그달까지의 가격만 준다. 사전학습 자료에 이 공개 가격이 들어 있었는지는 알 수 없다(보고서의 '사전학습 중복 가능성').
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON, MIN_MONTHS = 14, 36


def chronos2(xs: list[np.ndarray]) -> np.ndarray:
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    out = []
    for i in range(0, len(xs), 100):
        q, _ = pipe.predict_quantiles([{"target": x} for x in xs[i:i + 100]], prediction_length=HORIZON, cross_learning=False, quantile_levels=[0.5])
        out += [np.asarray(a)[0, :, 0] for a in q]
    return np.stack(out)


def timesfm25(xs: list[np.ndarray]) -> np.ndarray:
    import timesfm

    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    m.compile(timesfm.ForecastConfig(max_context=512, max_horizon=64, normalize_inputs=True, use_continuous_quantile_head=False,
                                     force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    return np.asarray(m.forecast(horizon=HORIZON, inputs=xs)[0])


def toto2(xs: list[np.ndarray]) -> np.ndarray:
    import torch
    from toto2 import Toto2Model

    m = Toto2Model.from_pretrained("Datadog/Toto-2.0-313m").eval()
    out = []
    for x in xs:
        pad = -len(x) % 32  # 32달 묶음으로만 받는다. 앞을 비우고 가려서 자료를 버리지 않는다
        t = torch.tensor(np.concatenate([np.full(pad, x[0], np.float32), x]))[None, None]
        seen = torch.ones_like(t, dtype=torch.bool)
        seen[..., :pad] = False
        with torch.no_grad():
            q = m.forecast({"target": t, "target_mask": seen, "series_ids": torch.zeros(1, 1, dtype=torch.long)},
                           horizon=HORIZON, decode_block_size=None, has_missing_values=bool(pad))
        out.append(q[4, 0, 0].float().numpy()[:HORIZON])
    return np.stack(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["chronos2", "timesfm25", "toto2"])
    args = parser.parse_args()
    s = pd.read_parquet(args.series)
    keys, xs = [], []
    for name, g in s.groupby("series", sort=False):
        price = np.exp(g.log_price.to_numpy()).astype(np.float32)
        for n in range(MIN_MONTHS, len(price) + 1):
            keys.append((name, g.month.iloc[n - 1]))
            xs.append(price[:n])
    for model in args.models:
        pred = globals()[model](xs)
        d = pd.DataFrame(np.log(np.maximum(pred, 1.0)), columns=[f"h{h}" for h in range(1, HORIZON + 1)])
        d.insert(0, "cut", [k[1] for k in keys])
        d.insert(0, "series", [k[0] for k in keys])
        d.to_parquet(args.out.with_name(f"{args.out.stem}_{model}.parquet"), index=False)
        print(model, len(d))


if __name__ == "__main__":
    main()
