"""H2: 일별 가격을 준 시계열 기반 모델(다시 배우지 않음)의 앞 64거래일 중앙값 경로.

    python scripts/research/r7/fm7.py inputs --data-dir data --out out/r7              # 본 환경. fm_inputs.npz
    (torch·chronos-forecasting·timesfm·toto-2 환경) python scripts/research/r7/fm7.py run --out out/r7 --models chronos2 timesfm25 toto2

기준일마다 그날까지의 같은 구간 거래일 값(최대 512개)만 준다. 결과는 마지막 값 대비 로그 변화 c1..c64다.
사전학습 자료에 이 공개 가격이 들어 있었는지는 알 수 없다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT, STEPS, FIRST, MIN_CONTEXT = 512, 64, "2016-01-01", 120


def inputs(data_dir: Path, out: Path) -> None:
    import data7 as X

    keys, rows = [], []
    for item in X.DAILY:
        d = X.days(data_dir, item)
        era, x, day = d.era.to_numpy(), d.x_raw.to_numpy(), d.index
        for i in np.flatnonzero(day >= FIRST):
            lo = max(0, i + 1 - CONTEXT)
            v = x[lo:i + 1][era[lo:i + 1] == era[i]]
            if len(v) >= MIN_CONTEXT:
                keys.append((item, str(day[i].date())))
                rows.append(np.concatenate([np.full(CONTEXT - len(v), np.nan), np.exp(v)]).astype(np.float32))
    np.savez_compressed(out / "fm_inputs.npz", item=[k[0] for k in keys], date=[k[1] for k in keys], x=np.stack(rows))
    print(len(keys), pd.Series([k[0] for k in keys]).value_counts().to_dict())


def chronos2(xs: list[np.ndarray]) -> np.ndarray:
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    out = []
    for i in range(0, len(xs), 100):
        # cross_learning을 켜면 한 묶음의 다른 시점(미래 가격)을 서로 본다
        q, _ = pipe.predict_quantiles([{"target": x} for x in xs[i:i + 100]], prediction_length=STEPS, cross_learning=False, quantile_levels=[0.5])
        out += [np.asarray(a)[0, :, 0] for a in q]
    return np.stack(out)


def timesfm25(xs: list[np.ndarray]) -> np.ndarray:
    import timesfm

    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    m.compile(timesfm.ForecastConfig(max_context=CONTEXT, max_horizon=STEPS, normalize_inputs=True, use_continuous_quantile_head=False,
                                     force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    out = []
    for i in range(0, len(xs), 200):
        out.append(np.asarray(m.forecast(horizon=STEPS, inputs=xs[i:i + 200])[0]))
    return np.concatenate(out)


def toto2(xs: list[np.ndarray]) -> np.ndarray:
    import torch
    from toto2 import Toto2Model

    m = Toto2Model.from_pretrained("Datadog/Toto-2.0-313m").eval()
    out, size = np.empty((len(xs), STEPS), np.float32), np.array([len(x) for x in xs])
    for n in np.unique(size):  # 길이가 같은 것끼리 묶는다
        pad, rows = -n % 32, np.flatnonzero(size == n)  # 32개 묶음으로만 받는다. 앞을 비우고 가린다
        for i in range(0, len(rows), 32):
            part = rows[i:i + 32]
            t = torch.tensor(np.stack([np.concatenate([np.full(pad, xs[j][0], np.float32), xs[j]]) for j in part]))[:, None]
            seen = torch.ones_like(t, dtype=torch.bool)
            seen[..., :pad] = False
            with torch.no_grad():
                q = m.forecast({"target": t, "target_mask": seen, "series_ids": torch.zeros(len(part), 1, dtype=torch.long)},
                               horizon=STEPS, decode_block_size=None, has_missing_values=bool(pad))
            out[part] = q[4, :, 0].float().numpy()[:, :STEPS]
    return out


def run(out: Path, models: list[str], limit: int | None) -> None:
    z = np.load(out / "fm_inputs.npz", allow_pickle=False)
    xs = [r[np.isfinite(r)] for r in z["x"][:limit]]
    for model in models:
        to = out / f"fm_{model}.parquet"
        if to.exists():
            continue
        pred = globals()[model](xs)
        last = np.array([x[-1] for x in xs])[:, None]
        d = pd.DataFrame(np.log(np.maximum(pred, 1.0) / last).astype(np.float32), columns=[f"c{j}" for j in range(1, STEPS + 1)])
        d.insert(0, "date", z["date"][:limit])
        d.insert(0, "item", z["item"][:limit])
        d.to_parquet(to, index=False)
        print(model, len(d), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["inputs", "run"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["chronos2", "timesfm25", "toto2"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.step == "inputs":
        inputs(args.data_dir, args.out)
    else:
        run(args.out, args.models, args.limit)


if __name__ == "__main__":
    main()
