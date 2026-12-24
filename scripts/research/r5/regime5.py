"""R5-REGIME: 일별 변동성·추세의 숨은 상태(앞으로만 거름)로 운영과 stack을 섞는다.

    python scripts/research/r5/regime5.py --data-dir data --r4 <4차 결과> --out out/r5   # 약 1분. crops5.py 다음

4차 위험 탐지는 "월 모델끼리 얼마나 다른가"로 큰 오차를 맞히려 했다. 여기서는 주 단위 일별 가격의 움직임 크기로 시장 상태를 나누고, 상태마다
최근에 어느 모델이 잘 맞았는지를 센다. HMM의 매개변수는 전년까지의 자료로 배우고, 상태 확률은 그 주까지의 관측으로 거르기만 한다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r4"), str(HERE.parent / "r3"), str(HERE.parent / "r2")]
import judge5 as J  # noqa: E402
import official as O  # noqa: E402

STATES, FORGET, FIRST = 2, 0.95, 2013
PAIR = ("oper_live", "stack")


def density(y: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * ((y[:, None] - mean) / sd) ** 2) / sd + 1e-300


def filtered(y: np.ndarray, start: np.ndarray, move: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """시점마다 그때까지의 관측만 쓴 상태 확률과 그 시점의 정규화 상수."""
    b = density(y, mean, sd)
    out, scale, p = np.empty_like(b), np.empty(len(y)), start
    for t in range(len(y)):
        a = (p @ move if t else p) * b[t]
        scale[t] = a.sum()
        p = out[t] = a / scale[t]
    return out, scale


def learn(y: np.ndarray, rounds: int = 60) -> tuple:
    """EM(Baum-Welch). 배우는 구간 안에서만 앞뒤를 보고, 예측에는 매개변수만 넘긴다. 상태 1이 변동이 큰 쪽이다."""
    start, move = np.full(STATES, 1 / STATES), np.array([[0.95, 0.05], [0.1, 0.9]])
    mean, sd = np.zeros(STATES), np.std(y) * np.array([0.6, 1.8])
    for _ in range(rounds):
        f, c = filtered(y, start, move, mean, sd)
        b, back = density(y, mean, sd), np.ones((len(y), STATES))
        for t in range(len(y) - 2, -1, -1):
            back[t] = move @ (b[t + 1] * back[t + 1]) / c[t + 1]
        g = f * back
        g /= g.sum(axis=1, keepdims=True)
        joint = move * (f[:-1].T @ (b[1:] * back[1:] / c[1:, None])) + 1  # 상태마다 가상 전이 한 번씩을 더해 0을 막는다
        move = joint / joint.sum(axis=1, keepdims=True)
        mean = (g * y[:, None]).sum(axis=0) / g.sum(axis=0)
        sd = np.sqrt((g * (y[:, None] - mean) ** 2).sum(axis=0) / g.sum(axis=0) + 1e-6)
        start = g[0]
    order = np.argsort(sd)
    return start[order], move[order][:, order], mean[order], sd[order]


def states(data_dir: Path, item: str) -> pd.Series:
    """주마다(금요일까지) 변동이 큰 상태일 확률. 해마다 매개변수를 전년까지로 다시 배운다."""
    s = np.log(O.series(data_dir, item)[O.group_of(item, 1)])
    week = s.resample("W-FRI").mean().dropna()
    step = week.diff().where(week.index.to_series().diff().dt.days <= 14).dropna()
    out = pd.Series(np.nan, index=step.index)
    for year in range(FIRST, step.index.year.max() + 1):
        past, now = step.index.year < year, step.index.year == year
        if past.sum() < 80 or not now.any():
            continue
        model = learn(step[past].to_numpy())
        p, _ = filtered(step[past | now].to_numpy(), *model)
        out[now] = p[past.sum():, 1]
    return out.dropna()


def combine(g: pd.DataFrame, pair=PAIR) -> pd.DataFrame:
    """달 순서로 지나가며 두 모델의 무게를 정한다. 점수는 목표 달이 이미 끝난 예측에서만 센다."""
    g = g.dropna(subset=list(pair)).sort_values(["month", "on"], ignore_index=True)
    pred, y = g[list(pair)].to_numpy(), g.actual.to_numpy()
    err, risky = np.abs(pred - y[:, None]), g.risky.fillna(0.5).to_numpy()
    month, goal = (pd.PeriodIndex(g[c], freq="M").astype("int64").to_numpy() for c in ("month", "goal"))
    names = ("dma", "dma_plain", "hard", "soft", "revert")
    out, weight = {n: np.full(len(g), np.nan) for n in names}, np.full(len(g), np.nan)
    for m in np.unique(month):
        now, know = month == m, np.isfinite(err).all(axis=1) & (goal < m)
        fade = FORGET ** (m - goal[know])
        e, r = err[know], risky[know]

        def share(w: np.ndarray, sharp: float = 1.0) -> np.ndarray:
            """무게 w로 잰 평균 오차의 역수 비. 표본이 적으면 반반이다(여섯 줄치)."""
            if w.sum() < 1e-9:
                return np.array([0.5, 0.5])
            mean = (w @ e + 6 * e.mean()) / (w.sum() + 6)
            v = mean ** (-2 * sharp)
            return v / v.sum()

        plain = share(fade)
        calm, storm = share(fade * (1 - r)), share(fade * r)
        for i in np.flatnonzero(now):
            w = (1 - risky[i]) * calm + risky[i] * storm
            weight[i] = w[1]
            out["dma"][i], out["dma_plain"][i] = pred[i] @ w, pred[i] @ plain
            out["soft"][i] = (1 - risky[i]) * pred[i, 1] + risky[i] * pred[i, 0]  # 상태 확률만으로 섞음: 조용하면 stack, 흔들리면 운영
            pick = storm if risky[i] > 0.5 else calm
            out["hard"][i] = pred[i, pick.argmax()]
            out["revert"][i] = pred[i, 1] if plain[1] > 0.55 else pred[i, 0]  # 최근 성적이 뚜렷이 좋을 때만 새 모델, 아니면 운영
    return g.assign(**out, weight_stack=weight)


def misread(g: pd.DataFrame, period: dict) -> list[dict]:
    """상태를 잘못 읽었을 때의 손실: 고른 모델이 더 나빴던 때와 그때 잃은 %p."""
    q = g[g.goal.between(*period["main"])].dropna(subset=["actual"])
    a, b = J.ape(q[PAIR[0]], q.actual), J.ape(q[PAIR[1]], q.actual)
    rows = []
    for how in ("hard", "soft", "dma", "revert"):
        e = J.ape(q[how], q.actual)
        best, worst = np.minimum(a, b), np.maximum(a, b)
        wrong = e > (a + b) / 2
        rows.append({"rule": how, "n": len(q), "mape": e.mean(), "oper": a.mean(), "stack": b.mean(), "perfect_choice": best.mean(), "always_wrong": worst.mean(),
                     "wrong_share": wrong.mean(), "loss_when_wrong_pp": (e - best)[wrong].mean(), "gain_when_right_pp": (worst - e)[~wrong].mean()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    d = pd.read_parquet(args.out / "dyn_crops.parquet")
    d = d[d.k.isin([1, 2, 3]) & d.same_kind]
    parts, rows, by_state = [], [], []
    for item, raw in (("onion", "onion"), ("clove", "garlic"), ("apple", "apple"), ("pear", "pear")):
        p = states(args.data_dir, raw)
        for k, g in d[d["item"] == item].groupby("k"):
            g = combine(g.assign(risky=p.reindex(pd.DatetimeIndex(g.date), method="ffill").to_numpy()))
            parts.append(g)
            rows += [{"item": item, "k": k, **r} for r in misread(g, J.CROPS)]
            q = g[g.goal.between("2017-01", "2026-12")].dropna(subset=["actual"])
            for name, use in (("흔들림(확률 0.5 초과)", q.risky > 0.5), ("잔잔함", q.risky <= 0.5)):
                by_state.append({"item": item, "k": k, "state": name, "n": int(use.sum()), **{c: J.ape(q[c], q.actual)[use.to_numpy()].mean() for c in (*PAIR, "last", "dma")}})
    pd.concat(parts, ignore_index=True).to_parquet(args.out / "regime.parquet", index=False)
    pd.DataFrame(rows).round(4).to_csv(args.out / "regime_loss.csv", index=False)
    pd.DataFrame(by_state).round(3).to_csv(args.out / "regime_states.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string())
    print(pd.DataFrame(by_state).round(2).to_string())


if __name__ == "__main__":
    main()
