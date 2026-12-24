"""R6-ADAPT: 이번 달을 얼마나 봤는지에 따라 전문가 M0~M16의 무게를 바꾼다.

    python scripts/research/r6/adapt6.py --out out/r6                    # 약 2분. adapt.parquet, adapt_weights.csv
    python scripts/research/r6/adapt6.py --out out/r6 --tag holdout      # 굳힌 코드로 빈 구간을 한 번 채점할 때

배우는 값은 모두 정답이 공개된(known_at <= 기준일) 앞선 예측에서만 온다. 이번 달 거래가 없는 날은 운영 예측을 그대로 쓴다.
주 후보는 adapt_smooth와 fixed_share 둘이다(RESEARCH_PLAN_R6.md 3.A).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HALF = {"M8_mtd05": "mtd", "M9_mtdw05": "mtd_w", "M10_last05": "last", "M11_ma3_05": "ma3", "M12_ma7_05": "ma7"}
PLAIN = {"M1_last": "last", "M2_ma3": "ma3", "M3_ma7": "ma7", "M4_ma14": "ma14", "M5_ma30": "ma30", "M6_mtd": "mtd", "M7_mtdw": "mtd_w", "M13_reanchor": "reanchor",
         "M14_stack": "stack", "M15_season": "season"}
MONTHS_PRIOR = 48  # 사전값의 무게(달 수)
PRIOR = np.array([0.0, 0.6, 0.3, -0.3, 0.0, 0.0])  # 7일(a, b·s), 당월 평균(a, b·s), 마지막−7일(a, b·s)
SHARE, ETAS, FADE, MIN_MONTHS, NEAR = 0.05, (1.0, 2.0, 5.0, 10.0, 20.0), 0.97, 12, 24
PRIMARY = ("adapt_smooth", "fixed_share")


def experts(t: pd.DataFrame) -> pd.DataFrame:
    """전문가마다 로그 예측. 거래가 없으면 비워 둔다."""
    out = {"M0_oper": t.oper} | {n: t[c] for n, c in PLAIN.items() if t[c].notna().any()}
    out |= {n: t.oper + 0.5 * (t[c] - t.oper_now) for n, c in HALF.items()}
    if t["item"].iloc[0] not in ("pork", "beef"):  # 마릿수가 없으면 가중평균은 단순평균과 같다
        out = {k: v for k, v in out.items() if k not in ("M7_mtdw", "M9_mtdw05")}
    e = pd.DataFrame(out)
    seen = t.seen.notna()
    e["M14_stack"] = e["M14_stack"].fillna(t.oper) if "M14_stack" in e else np.nan
    if "M13_reanchor" in e:
        e["M13_reanchor"] = e["M13_reanchor"].fillna(t.oper)
    e["M4_ma14"] = e["M4_ma14"].fillna(e["M5_ma30"])
    e = e.dropna(axis=1, how="all")
    return e.where(seen, np.nan).assign(M0_oper=t.oper)


def smooth_design(t: pd.DataFrame, share: np.ndarray) -> np.ndarray:
    e = np.column_stack([t.ma7 - t.oper_now, t.mtd - t.oper_now, t["last"] - t.ma7])
    return np.column_stack([e[:, 0], e[:, 0] * share, e[:, 1], e[:, 1] * share, e[:, 2], e[:, 2] * share])


def ridge(z: np.ndarray, y: np.ndarray, w: np.ndarray, months: int, prior: np.ndarray) -> np.ndarray:
    """달마다 무게 합이 1인 최소제곱을 사전값 쪽으로 MONTHS_PRIOR달치 무게로 당긴다."""
    if months == 0:
        return prior
    a = (z * w[:, None]).T @ z
    lam = np.diag(np.diag(a) / months * MONTHS_PRIOR + 1e-9)
    return np.linalg.solve(a + lam, (z * w[:, None]).T @ y + lam @ prior)


def softmax(v: np.ndarray) -> np.ndarray:
    v = np.exp(v - v.max(axis=-1, keepdims=True))
    return v / v.sum(axis=-1, keepdims=True)


def monthly_loss(err: np.ndarray, goal: np.ndarray, box: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """목표 달 × 구간 × 전문가의 평균 절대 로그 오차. 같은 달의 여러 날은 한 표본이다."""
    out = np.full((len(goals), 3, err.shape[1]), np.nan)
    at = np.searchsorted(goals, goal)
    for g in range(len(goals)):
        for b in range(3):
            use = (at == g) & (box == b)
            if use.any():
                out[g, b] = err[use].mean(axis=0)
    return out


def share_path(loss: np.ndarray, eta: float, share: float) -> np.ndarray:
    """첫 달부터 차례로 고친 무게. path[i]는 i달까지 본 뒤의 무게다."""
    w, path = np.full(loss.shape[1], 1 / loss.shape[1]), []
    for row in loss:
        w = w * np.exp(-eta * (row - row.min()))
        w = w / w.sum()
        w = (1 - share) * w + share / len(w)
        path.append(w)
    return np.array(path)


def run(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """한 품목·한 거리."""
    t = t.sort_values(["month", "on"], ignore_index=True)
    e = experts(t)
    names, p = list(e), e.to_numpy(float)
    seen, y, base = t.seen.notna().to_numpy(), t.actual.to_numpy(float), t.oper.to_numpy(float)
    goal = pd.PeriodIndex(t.goal, freq="M").astype("int64").to_numpy()
    asof, known_at = t.origin.to_numpy(), t.known_at.to_numpy()
    s = t.s.fillna(0).to_numpy()
    by_day = (t.on / pd.PeriodIndex(t.month, freq="M").days_in_month).to_numpy()
    box, box_day = np.minimum((s * 3).astype(int), 2), np.minimum((by_day * 3).astype(int), 2)
    err, ok = np.abs(p - y[:, None]), seen & np.isfinite(y) & np.isfinite(p).all(axis=1)
    use_names = ("adapt_smooth", "smooth_day", "smooth_free", "fixed_share", "fixed_share_arith", "fixed_share_day", "hedge", "ewa_fade", "bma", "stacking", "dynamic_pick", "gated_mix", "inverse_mse")
    out = {n: base.copy() for n in use_names}
    goals = np.unique(goal[ok])
    first_known = pd.Series(known_at[ok]).groupby(goal[ok]).first().reindex(goals).to_numpy()
    loss = {"s": monthly_loss(err[ok], goal[ok], box[ok], goals), "day": monthly_loss(err[ok], goal[ok], box_day[ok], goals)}
    state = np.column_stack([s, t.vol.to_numpy(float), np.abs(t.ma7 - t.oper_now).to_numpy(float)])
    z_s, z_d = smooth_design(t, s), smooth_design(t, by_day)
    month_weight = 1 / pd.Series(goal).map(pd.Series(goal[ok]).value_counts()).to_numpy(float)
    log = []
    key = pd.Series(t.month + np.where(t.on < 3, "a", "b"))
    for _, rows in t.groupby(key.to_numpy(), sort=True).groups.items():
        rows = np.asarray(rows)
        rows = rows[seen[rows] & np.isfinite(p[rows]).all(axis=1)]
        if not len(rows):
            continue
        now = asof[rows].min()
        learn = ok & (known_at <= now)
        n_goal = int((first_known <= now).sum())
        w = month_weight[learn]
        for name, z, prior in (("adapt_smooth", z_s, PRIOR), ("smooth_day", z_d, PRIOR), ("smooth_free", z_s, np.zeros(6))):
            b = ridge(z[learn], (y - base)[learn], w, n_goal, prior)
            out[name][rows] = base[rows] + z[rows] @ b
            if name == "adapt_smooth":
                log.append({"month": t.month[rows[0]], "on_from": int(t.on[rows[0]]), "method": name, "box": "", **dict(zip(("ma7_a", "ma7_s", "mtd_a", "mtd_s", "last_a", "last_s"), b.round(4)))})
        # 사전값이 0인 smooth_free는 당기는 방향의 영향을 보려는 것이다
        equal = np.full(len(names), 1 / len(names))
        for kind, boxes in (("s", box), ("day", box_day)):
            for b in range(3):
                here = rows[boxes[rows] == b]
                if not len(here):
                    continue
                past = loss[kind][:n_goal, b]
                past = past[np.isfinite(past).all(axis=1)]
                if len(past) < MIN_MONTHS:
                    weights = {n: equal for n in ("fixed_share", "hedge", "ewa_fade", "bma", "inverse_mse", "stacking")}
                else:
                    unit = past[:, 0].mean()
                    q, age = past / unit, np.arange(len(past))[::-1]
                    weights = {"fixed_share": pick(q, SHARE), "hedge": pick(q, 0.0)}
                    if kind == "s":
                        weights["ewa_fade"] = softmax(-2.0 * (FADE ** age) @ (q - q.min(axis=1, keepdims=True)))
                        weights["bma"] = softmax(-0.5 * len(past) * np.log((past**2).mean(axis=0)))
                        inv = 1 / ((FADE ** age) @ past**2)
                        weights["inverse_mse"] = inv / inv.sum()
                        k = learn & (box == b)
                        a, d = p[k] - y[k, None], np.sqrt(month_weight[k])
                        v, _ = nnls(np.vstack([a * d[:, None], np.full(len(names), 1e3), np.eye(len(names)) * np.sqrt((a**2 * d[:, None] ** 2).sum(axis=0).mean()) * 0.3]),
                                    np.concatenate([np.zeros(len(a)), [1e3], equal * np.sqrt((a**2 * d[:, None] ** 2).sum(axis=0).mean()) * 0.3]))
                        weights["stacking"] = v / v.sum()
                if kind == "day":
                    out["fixed_share_day"][here] = p[here] @ weights["fixed_share"]
                    continue
                for n, v in weights.items():
                    out[n][here] = p[here] @ v
                out["fixed_share_arith"][here] = np.log(np.exp(p[here]) @ weights["fixed_share"])
                log.append({"month": t.month[here[0]], "on_from": int(t.on[here[0]]), "method": "fixed_share", "box": b, **dict(zip(names, weights["fixed_share"].round(4)))})
        # 가까운 상태: 관측 비율, 변동성, 이탈 크기가 비슷했던 앞선 날에서 잘 맞은 전문가
        if n_goal >= MIN_MONTHS:
            sd = state[learn].std(axis=0) + 1e-9
            ref, g, le = state[learn] / sd, goal[learn], err[learn]
            for i in rows:
                d = ((ref - state[i] / sd) ** 2).sum(axis=1)
                near = np.argsort(d)[:NEAR * 6]
                _, firsts = np.unique(g[near], return_index=True)  # 한 목표 달에서 가장 가까운 하루만
                near = near[np.sort(firsts)[:NEAR]]
                m = le[near].mean(axis=0)
                out["dynamic_pick"][i] = p[i, m.argmin()]
                kernel = np.exp(-0.5 * d[near])
                out["gated_mix"][i] = p[i] @ softmax(-5 * (kernel @ le[near]) / (kernel.sum() + 1e-12) / (le[:, 0].mean()))
    t = pd.concat([t, e.add_prefix("x_"), pd.DataFrame(out)], axis=1)
    third = np.minimum((s * 3).astype(int), 2)
    weighted = "M9_mtdw05" if "M9_mtdw05" in e else "M8_mtd05"
    t["switch"] = np.where(~seen, base, np.select([third == 0, third == 1], [base, e[weighted]], e["M12_ma7_05"]))
    t["switch_raw7"] = np.where(~seen, base, np.select([s < 1 / 3, s < 0.85], [base, e[weighted]], e["M3_ma7"]))
    t["M16_equal"] = np.where(seen, e.mean(axis=1), base)
    return t, pd.DataFrame(log)


def pick(loss: np.ndarray, share: float) -> np.ndarray:
    """학습률은 앞선 달의 표본 밖 결합 손실이 가장 작았던 것. 결합 손실은 손실의 가중평균으로 어림한다(볼록성의 위쪽 값)."""
    best, out = np.inf, None
    for eta in ETAS:
        path = share_path(loss, eta, share)
        before = np.vstack([np.full(loss.shape[1], 1 / loss.shape[1]), path[:-1]])
        total = (before * loss).sum()
        if total < best:
            best, out = total, path[-1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    t = pd.read_parquet(args.out / f"frame_{args.tag}.parquet")
    groups = [g for _, g in t.groupby(["item", "k"], sort=False)]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(run, groups))
    d = pd.concat([a for a, _ in done], ignore_index=True)
    d.to_parquet(args.out / f"adapt_{args.tag}.parquet", index=False)
    pd.concat([w.assign(item=g["item"].iloc[0], k=g.k.iloc[0]) for (_, w), g in zip(done, groups)]).to_csv(args.out / f"adapt_weights_{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
