"""나라를 넘어 같은 뜻을 갖는 특징표. -> r14/table14.parquet

모든 값은 그 줄 자신의 과거만 쓴다. 단위는 로그 변화이고, 배울 때 그 줄의 평소 움직임(s)으로 나눈다. 나라 이름, 통화, 수준, 달력의 달은 넣지 않는다.
수확철은 U(지난 다섯 해 같은 때의 움직임)로만 들어가므로 남반구와 북반구가 같은 뜻이 된다.
정답: h=1은 다음 달 평균(t+2~t+5), 3·6·12는 그만큼 뒤의 달 평균. 앞으로 한 달 안의 최대 오름·내림(hi, lo)도 적는다.
"""

import numpy as np
import pandas as pd
from common14 import OUT

H = {1: 2, 2: 6, 3: 10, 6: 22, 9: 34, 12: 46}
LAG = {"KR": 1, "IN": 1, "MX": 2, "LK": 1, "US": 2}                   # 나머지(유럽)는 2칸
CH = (1, 2, 4, 8, 12, 24, 48)


def one(x: np.ndarray) -> pd.DataFrame:
    n = len(x)
    s = pd.Series(x)
    back = lambda k: s.shift(k).to_numpy()
    f = {f"c{k}": x - back(k) for k in CH}
    for w in (4, 13, 48, 144):
        f[f"m{w}"] = x - s.rolling(w, min_periods=max(2, w // 2)).mean().to_numpy()
    d = s.diff()
    f["vol"] = d.rolling(48, min_periods=16).std().to_numpy()
    f["volr"] = np.log((d.abs().rolling(4, min_periods=2).mean() + 1e-3) / (d.abs().rolling(48, min_periods=16).mean() + 1e-3)).to_numpy()
    hi, lo = s.rolling(48, min_periods=16).max(), s.rolling(48, min_periods=16).min()
    f["range"] = ((s - lo) / (hi - lo).clip(lower=0.01)).to_numpy()
    sea = np.vstack([back(48 * j) for j in range(1, 6)])
    cnt = np.isfinite(sea).sum(0)
    with np.errstate(all="ignore"):
        f["norm"] = np.where(cnt >= 2, x - np.nanmean(np.where(cnt >= 2, sea, 0), axis=0), np.nan)
        for h, a in H.items():
            fut = np.vstack([s.shift(-(a + j)).to_numpy() for j in range(4)])
            y = np.where(np.isfinite(fut).sum(0) >= 3, np.nanmean(np.where(np.isfinite(fut).sum(0) >= 3, fut, 0), axis=0), np.nan) - x
            f[f"y{h}"] = y
            Y = pd.Series(y)
            m = np.vstack([Y.shift(48 * j).to_numpy() for j in range(1, 6)]) if h < 12 else np.vstack([Y.shift(48 * j).to_numpy() for j in range(2, 7)])
            k = np.isfinite(m).sum(0)
            f[f"U{h}"] = np.where(k >= 1, np.nanmean(np.where(k >= 1, m, 0), axis=0), np.nan)
            f[f"S{h}"] = np.where(k >= 3, np.nanstd(np.where(k >= 3, m, 0), axis=0), np.nan)
            f[f"L{h}"] = m[0]
            ok = Y.shift(a + 4 + 2).abs()                               # 이미 알려진 정답만
            f[f"s{h}"] = ok.expanding(min_periods=24).mean().to_numpy()
        w = np.vstack([s.shift(-j).to_numpy() for j in range(1, 5)])
        good = np.isfinite(w).sum(0) >= 3
        f["hi"], f["lo"] = np.where(good, np.nanmax(np.where(good, w, 0), axis=0) - x, np.nan), np.where(good, np.nanmin(np.where(good, w, 0), axis=0) - x, np.nan)
    return pd.DataFrame(f)


def main(name: str = "table14.parquet") -> None:
    d, out = pd.read_parquet(OUT / "index14.parquet"), []
    for (c, i, _), g in d.groupby(["country", "item", "seg"]):
        g = g.set_index("t").p
        x = g.reindex(range(g.index[0], g.index[-1] + 1)).ffill(limit=2)     # 두 칸까지의 빈칸은 앞 값으로(뒤 값을 쓰면 유출)
        if len(x) < 60:
            continue
        f = one(x.to_numpy(float))
        f.insert(0, "t", x.index.to_numpy())
        f.insert(0, "p", x.to_numpy())
        f.insert(0, "item", i)
        f.insert(0, "country", c)
        out.append(f[np.isfinite(f.p)])
    f = pd.concat(out, ignore_index=True)
    f["lag"] = f.country.map(LAG).fillna(2).astype(int)
    f.to_parquet(OUT / name)
    print(f.shape, f.groupby("country").size().to_dict())


if __name__ == "__main__":
    main()
