"""연구 실험이 함께 쓰는 채점, 채택 판정, 실험 기록."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SELECT, CONFIRM = (2017, 2021), (2022, 2026)
MIN_GAIN, MIN_YEARS = 0.3, 4  # 확인 기간에 이만큼(%p), 5년 중 이만큼 이상 나아야 통과
GUARD = 0.3  # 12월 예측, 1~3개월, 큰 오차가 이만큼(%p) 넘게 나빠지면 탈락
STAGES = [0, 3, 6, 99]
FLAT = 0.03  # 기준 가격에서 3% 안의 움직임은 보합으로 본다


def ape(pred, actual):
    """로그 가격의 절대 오차율(%)."""
    return np.abs(np.exp(np.asarray(pred, float) - np.asarray(actual, float)) - 1) * 100


def stage(h) -> np.ndarray:
    return np.digitize(h, STAGES[1:], right=True)


def staged(err: pd.DataFrame, methods: list[str], by: list[str]) -> pd.DataFrame:
    """1~3, 4~6, 7개월 이상의 평균을 같은 비중으로 평균한다. err에는 h와 방법별 오차가 있다."""
    return err.assign(stage=stage(err.h)).groupby([*by, "stage"])[methods].mean().groupby(level=by).mean()


def errors(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    df = df.dropna(subset=["actual"])
    if df[methods].isna().any().any():
        raise ValueError(f"빈 예측이 있습니다: {df[methods].isna().sum()[lambda s: s > 0].to_dict()}")
    return df.assign(**{m: ape(df[m], df.actual) for m in methods})


def bootstrap(gain_by_year: pd.Series, draws: int = 5000) -> tuple[float, float]:
    """해를 통째로 다시 뽑은 평균 개선의 90% 구간. 음수면 좋아진 것이다."""
    v = gain_by_year.to_numpy()
    means = v[np.random.default_rng(0).integers(len(v), size=(draws, len(v)))].mean(axis=1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def judge(df: pd.DataFrame, candidates: list[str], base: str = "base") -> pd.DataFrame:
    """품목 하나의 모든 후보를 채점한다. challenger는 고르는 기간 1등이고, 통과할 수 있는 것도 그 하나뿐이다."""
    methods = [base, *candidates]
    err = errors(df[df.year.between(SELECT[0], CONFIRM[1])], methods)
    is_confirm = err.year >= CONFIRM[0]
    sel, con = err[~is_confirm], err[is_confirm]
    s, c = (staged(e.assign(all=0), methods, ["all"]).iloc[0] for e in (sel, con))
    yearly = staged(err, methods, ["year"])
    december = con[con.cut.dt.month == 11][methods].mean()
    near = con[con.h <= 3][methods].mean()
    tail = con[methods].apply(lambda x: x[x >= x.quantile(0.9)].mean())
    best = s[candidates].idxmin()
    rows = []
    for m in candidates:
        gain = yearly[m] - yearly[base]
        wins = int((gain.loc[CONFIRM[0]:] < 0).sum())
        guard = max(december[m] - december[base], near[m] - near[base], tail[m] - tail[base])
        ok = s[m] < s[base] and c[base] - c[m] >= MIN_GAIN and wins >= MIN_YEARS and guard <= GUARD
        low, high = bootstrap(gain)
        rows.append({"candidate": m, "select_base": s[base], "select": s[m], "confirm_base": c[base],
                     "confirm": c[m], "better_years": wins, "december_base": december[base],
                     "december": december[m], "near_base": near[base], "near": near[m], "tail_base": tail[base],
                     "tail": tail[m], "gain_low": low, "gain_high": high, "challenger": m == best,
                     "meets_all": bool(ok), "passed": bool(ok and m == best)})
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame, method: str, now: str = "now") -> dict[str, float]:
    """RESEARCH_MISSION.md 7.3의 점 예측 지표. now는 예측 시점의 현재 가격(로그)이다."""
    d = df.dropna(subset=["actual", method])
    p, a, n = (np.exp(d[c].to_numpy(float)) for c in (method, "actual", now))
    e, rel = p - a, p / a - 1
    naive = np.abs(np.exp(d["last_year"]) - a).mean()
    up, up_hat = np.log(a / n), np.log(p / n)
    three = lambda x: np.where(np.abs(x) < FLAT, 0, np.sign(x))  # noqa: E731
    moved = np.abs(up_hat) > 1e-9  # 현재 가격 유지는 방향을 말하지 않은 것이라 2분류에서 뺀다
    return {"n": len(d), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean()), "MAPE": np.abs(rel).mean() * 100,
            "WAPE": np.abs(e).sum() / a.sum() * 100, "sMAPE": (2 * np.abs(e) / (p + a)).mean() * 100,
            "MASE": np.abs(e).mean() / naive, "ME": e.mean(), "bias_pct": rel.mean() * 100,
            "MdAPE": np.median(np.abs(rel)) * 100, "P90_APE": np.quantile(np.abs(rel), 0.9) * 100,
            "direction2": (np.sign(up)[moved] == np.sign(up_hat)[moved]).mean() * 100 if moved.any() else np.nan,
            "direction3": (three(up) == three(up_hat)).mean() * 100}


def record(path: Path, prefix: str, item: str, table: pd.DataFrame, notes: dict[str, str], meta: dict) -> None:
    """실험마다 한 줄씩 JSONL에 남긴다. 같은 번호는 새 결과로 바꾼다."""
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    new = []
    for r in table.itertuples():
        new.append({"experiment_id": f"{prefix}-{item.upper()}-{r.candidate}", "commodity": item,
                    "hypothesis": notes[r.candidate], "baseline_model": "production", "candidate_model": r.candidate,
                    "baseline_mape": round(r.confirm_base, 2), "candidate_mape": round(r.confirm, 2),
                    "improvement_pp": round(r.confirm_base - r.confirm, 2),
                    "select_improvement_pp": round(r.select_base - r.select, 2), "improved_years": r.better_years,
                    "december_improvement_pp": round(r.december_base - r.december, 2),
                    "gain_90pct": [round(r.gain_low, 2), round(r.gain_high, 2)], "selected": bool(r.challenger),
                    "decision": "PASS" if r.passed else "REJECT", **meta})
    ids = {n["experiment_id"] for n in new}
    rows = [o for o in old if o["experiment_id"] not in ids] + new
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
