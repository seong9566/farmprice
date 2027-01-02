"""13차 바탕 자료: 12월 29일까지의 가격 줄(series13)과 특징표(frame13)를 10차 함수로 다시 만든다.

    python scripts/research/r13/base13.py      # r13/series13.parquet, r13/frame13.parquet

특징은 모두 그날까지 나온 값으로만 만든다(12차까지의 유출 검사를 통과한 함수 그대로). 13차 유출 검사는 audit13.py에서 다시 한다.
"""

import sys

import numpy as np
import pandas as pd
from common13 import OUT, R, W
from truth13 import Truth

sys.path[:0] = [str(R / p) for p in ("r10", "r9", "r8")]


def series(T: Truth) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_parquet(W / "r10start/baseline/series8.parquet")
    import series8 as S

    k = T.kamis
    keep, S.load = S.load, lambda _: k
    try:
        new, _ = S.build(None)
    finally:
        S.load = keep
    last = s.groupby("key").date.max()
    add = [new[new.date > new.key.map(last).fillna(pd.Timestamp("1900-01-01"))]]
    for i, g in T.live.items():
        g = g[g.index > last[i]]
        add.append(pd.DataFrame({"date": g.index, "x": g.price.to_numpy(), "heads": g.heads.to_numpy(), "key": i}))
    s = pd.concat([s, *add], ignore_index=True).sort_values(["key", "date"]).reset_index(drop=True)
    return s[~s.duplicated(["key", "date"])], pd.read_csv(W / "r10start/baseline/series_meta.csv")


def main() -> None:
    import frame10 as X
    import series8 as S

    T = Truth()
    s, meta = series(T)
    k = T.kamis
    S.load = lambda _: k
    f = X.build(s, meta, None)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_parquet(OUT / "series13.parquet")
    f.to_parquet(OUT / "frame13.parquet")
    print(s.shape, s.groupby("key").date.max().value_counts().head(), f.shape, f.date.max())
    old = pd.read_parquet(W / "r11/parity_live.parquet")
    m = old.merge(f, on=["key", "date"], suffixes=("", "_n"))
    for c in ("now", "chg7", "yoy", "norm_dev", "y_d30", "U_m1"):
        print(c, float(np.nanmax(np.abs(m[c] - m[c + "_n"]))))


if __name__ == "__main__":
    main()
