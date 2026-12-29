"""행동 모델 방식 비교(지시문 9절): 규칙, 통계, 머신러닝, 신경망, 강화학습, 역강화학습, 로컬 언어 모델, 섞은 것.

    python scripts/research/r11/agents11.py --part tabular   # agents_tab.csv: 돼지 도축·수입·재고를 규칙/릿지/LightGBM/CatBoost/신경망/섞은 것으로
    python scripts/research/r11/agents11.py --part storage   # agents_storage.csv: 양파 저장업체 출고를 평년 달력/행동식/최적 계획(강화학습이 도달할 답을 뒤에서부터 푼 것)/역강화학습으로
    python scripts/research/r11/agents11.py --part llm --model qwen.gguf   # agents_llm.csv: 이름과 연도를 지운 상황을 로컬 언어 모델에 물음

언어 모델에는 품목·연도·실제 값 이름을 주지 않는다(이미 아는 결과를 말하는 것을 막으려고). 언어 모델의 답은 행동 자료가 아니라 채점 대상이다.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import behav11 as H
import data11 as D
import onion11 as O
import onionfc11 as F


def tabular() -> None:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    r = pd.read_parquet(D.W / "r11/behav_head_pred.parquet")
    mk = {"통계(릿지)": None, "머신러닝(LightGBM)": lambda: LGBMRegressor(n_estimators=120, num_leaves=7, min_child_samples=12, learning_rate=0.05, verbose=-1, num_threads=2, random_state=1), "머신러닝(CatBoost)": lambda: CatBoostRegressor(iterations=150, depth=3, learning_rate=0.05, verbose=0, random_seed=1, thread_count=2),
          "신경망(MLP 3개 평균)": lambda: [make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1.0, max_iter=400, random_state=s)) for s in range(3)]}
    rows, keep = [], []
    for t in ("kill", "imports", "stock_dom"):
        for h in (1, 3):
            z = r[(r.target == t) & (r.h == h)].dropna(subset=["actual", "n"]).reset_index(drop=True)
            cols = H.AR + H.BEH[t]
            y = z.actual - z["add"] - z.n
            for name, f in mk.items():
                p, t0 = np.full(len(z), np.nan), time.time()
                for yy in range(2015, 2027):
                    i = (z.origin.dt.year == yy).to_numpy()
                    a = (z.known < pd.Timestamp(yy, 1, 1)).to_numpy()
                    if not i.any() or a.sum() < 30:
                        continue
                    if f is None:
                        p[i] = H.ridge(z.loc[a, cols].to_numpy(float), y[a].to_numpy(), z.loc[i, cols].to_numpy(float))
                    else:
                        x = z[cols].fillna(z.loc[a, cols].median()).fillna(0)
                        m = f()
                        p[i] = np.mean([q.fit(x[a], y[a] / y[a].std()).predict(x[i]) * y[a].std() for q in (m if isinstance(m, list) else [m])], axis=0)
                z[name] = z["add"] + z.n + p
                z[f"초_{name}"] = time.time() - t0
            z["규칙(평년+최근 벌어짐)"] = z.norm
            names = ["규칙(평년+최근 벌어짐)", *mk]
            z["하이브리드(규칙+통계+머신러닝)"] = z[["규칙(평년+최근 벌어짐)", "통계(릿지)", "머신러닝(LightGBM)"]].mean(axis=1)
            for lo, hi, w in (("2016-01", "2021-12", "2016~2021"), ("2022-01", "2026-11", "2022~2026")):
                g = z[(z.goal >= lo) & (z.goal <= hi)].dropna(subset=names)
                for n in [*names, "하이브리드(규칙+통계+머신러닝)"]:
                    rows.append({"behavior": t, "h": h, "period": w, "n": len(g), "agent": n, "mape": (np.abs(np.expm1(g[n] - g.actual)) * 100).mean(), "seconds": z.get(f"초_{n}", pd.Series([0.0])).iloc[0]})
    t = pd.DataFrame(rows)
    t.to_csv(D.W / "r11/agents_tab.csv", index=False)
    print(t.pivot_table(index="agent", columns=["behavior", "h", "period"], values="mape", sort=False).round(2).to_string())


MONTHS = [9, 10, 11, 12, 1, 2, 3]


def seasons() -> pd.DataFrame:
    """연산마다 월말 누적 출고율(조사일을 월말로 맞춤)과 그때 상황."""
    r, mp, rows = D.release().dropna(subset=["frac"]), F.month_price(), []
    for c, g in r.sort_values("sd").groupby("crop_year"):
        if len(g) < 4 or c < 2011:
            continue
        s = F.state_at(pd.Timestamp(c, 8, 31))
        f = {m: float(np.interp(O.MONTH_END[m], [0, 30, *g.sd, 305], [0, 0.01, *g.frac, 1.0])) for m in [8, *MONTHS]}
        seen = {m: (float(x), float(y)) for m, x, y in zip(g.m, g.sd, g.frac)}  # 조사한 날과 그날 누적 출고율
        px = {m: mp.get(pd.Period(f"{c if m >= 7 else c + 1}-{m:02d}", "M"), np.nan) for m in [8, *MONTHS]}
        rows.append({"crop": c, "cost": s.cost, "last_margin": s.last_margin, "intake": np.log(s.intake / s.norm_intake), "normal": s.normal, "f": f, "p": px, "seen": seen})
    return pd.DataFrame(rows)


def value_path(px, normal, cost, th, lam, carry, rush, loss_av, soft=True):
    """재고 1을 9~3월에 나눠 파는 문제를 뒤에서부터 푼다. 상태는 남은 몫(0~1을 20칸). 행동은 이번 달 팔 몫. 반환: 달마다 누적 출고율.
    기대 가격 = 지금 가격이 평년 쪽으로 th만큼 돌아가고 계절을 따른다. lam: 덜 합리적인 정도(작을수록 무작위). rush: 한꺼번에 팔 때 드는 비용."""
    grid = np.linspace(0, 1, 21)
    share, out, dev = 1.0, {}, None
    for j, m in enumerate(MONTHS):
        prev = MONTHS[j - 1] if j else 8
        dev = px[prev] - normal[prev - 1]                                         # 지난달까지 본 값
        fut = [np.exp(normal[k - 1] + dev * th ** (i + 1) - cost) for i, k in enumerate(MONTHS[j:])]
        V = np.zeros(21)
        pol = None
        for i in range(len(fut) - 1, -1, -1):
            k = MONTHS[j:][i]
            keep = 1 - O.LOSS.get(k, 0.03) - carry
            gain = fut[i] - 1
            u = gain if gain >= 0 else loss_av * gain
            Q = np.full((21, 21), -1e9)                                          # 남은 몫 a → 팔고 b 남김
            for a in range(21):
                b = np.arange(a + 1)
                q = grid[a] - grid[b]
                Q[a, : a + 1] = q * (1 + u) - rush * q**2 + keep * np.interp(grid[b], grid, V)
            if i == len(fut) - 1:
                Q[:, 1:] -= 0.6 * grid[1:] * 1.0                                 # 3월 말에 남은 것은 햇양파 때문에 값이 크게 떨어진다
            if soft:
                w = np.exp((Q - Q.max(axis=1, keepdims=True)) * lam)
                w[Q < -1e8] = 0
                w /= w.sum(axis=1, keepdims=True)
                V = (w * np.where(Q < -1e8, 0, Q)).sum(axis=1)
                pol = w @ grid
            else:
                V, pol = Q.max(axis=1), grid[Q.argmax(axis=1)]
        share = float(np.interp(share, grid, pol))
        out[m] = 1 - share
    return out


def storage() -> None:
    d = seasons()
    from scipy.optimize import minimize

    def err(rowset, x):
        th, lam, carry, rush, la = 1 / (1 + np.exp(-x[0])), np.exp(x[1]), 0.05 / (1 + np.exp(-x[2])), np.exp(x[3]), 1 + 2 / (1 + np.exp(-x[4]))
        e = []
        for r in rowset.itertuples():
            v = value_path(r.p, r.normal, r.cost, th, lam, carry, rush, la)
            e += [(v[m] - r.f[m]) ** 2 for m in MONTHS if m in r.seen]
        return float(np.mean(e))

    rows, par = [], []
    for c in d.crop[d.crop >= 2016]:
        tr, te = d[d.crop < c], d[d.crop == c].iloc[0]
        cal = {m: tr.f.iloc[-6:].map(lambda f, m=m: f[m]).mean() for m in MONTHS}
        s = F.state_at(pd.Timestamp(c, 9, 22))
        gm, gl, gs = F.behaviour(c)
        beh = {m: float(O.sigm(O.logit(cal[m]) + (gm * (s.price - s.cost) - gl * s.last_margin - gs * te.intake))) for m in MONTHS}
        rl = value_path(te.p, te.normal, te.cost, 0.85, 1, 0.01, 0.05, 1.0, soft=False)
        fit = minimize(lambda x, tr=tr: err(tr, x), [1.7, 3.0, -1.0, -0.5, 0.0], method="Nelder-Mead", options={"maxiter": 60})
        x = fit.x
        q = (1 / (1 + np.exp(-x[0])), np.exp(x[1]), 0.05 / (1 + np.exp(-x[2])), np.exp(x[3]), 1 + 2 / (1 + np.exp(-x[4])))
        irl = value_path(te.p, te.normal, te.cost, *q)
        par.append({"crop": c, "가격이 평년으로 덜 돌아온다고 보는 정도": q[0], "합리성": q[1], "보관비(월)": q[2], "몰아 팔 때 비용": q[3], "손실 회피 배수": q[4]})
        for j, m in enumerate(MONTHS):
            if m in te.seen:
                was = [k for k in [8, *MONTHS[:j]] if k in te.seen]
                c8 = {8: tr.f.iloc[-6:].map(lambda f: f[8]).mean(), **cal}
                gap = 0.0
                if was:  # 조사한 날 그대로 견준다(월말로 맞춘 값에는 다음 조사가 섞인다)
                    sd, fr = te.seen[was[-1]]
                    gap = O.logit(fr) - O.logit(float(np.interp(sd, [0, 30, *[O.MONTH_END[k] for k in c8]], [0, 0.01, *c8.values()])))
                rows.append({"crop": c, "m": m, "actual": te.f[m], "규칙(평년 달력)": cal[m], "규칙(달력+직전 조사의 벌어짐)": float(O.sigm(O.logit(cal[m]) + 0.7 * gap)), "통계(행동식)": beh[m], "최적 계획(이익 최대, 자료로 배우지 않음)": rl[m], "역강화학습(행동에서 되짚은 선호)": irl[m], "하이브리드(달력+역강화학습)": (cal[m] + irl[m]) / 2, "하이브리드(직전 조사 규칙+역강화학습)": (float(O.sigm(O.logit(cal[m]) + 0.7 * gap)) + irl[m]) / 2})
    t = pd.DataFrame(rows)
    t.to_csv(D.W / "r11/agents_storage_pred.csv", index=False)
    pd.DataFrame(par).to_csv(D.W / "r11/agents_storage_irl.csv", index=False)
    s = pd.DataFrame([{"agent": c, "n": len(t), "crops": t.crop.nunique(), "mae_pp": (t[c] - t.actual).abs().mean() * 100, "worst_pp": (t[c] - t.actual).abs().max() * 100, "early_hit_pct": (np.sign(t[c] - t["규칙(평년 달력)"]) == np.sign(t.actual - t["규칙(평년 달력)"])).mean() * 100 if "규칙" not in c else np.nan} for c in t.columns[3:]])
    s.to_csv(D.W / "r11/agents_storage.csv", index=False)
    print(s.round(2).to_string())
    print(pd.DataFrame(par).round(3).to_string())


def llm(path: str) -> None:
    from llama_cpp import Llama

    m = Llama(model_path=path, n_ctx=1024, n_threads=4, verbose=False, seed=11)
    t = pd.read_csv(D.W / "r11/agents_storage_pred.csv")
    d = seasons().set_index("crop")
    rows, t0 = [], time.time()
    for r in t.itertuples():
        q, cal = d.loc[r.crop], t.loc[r.Index, "규칙(평년 달력)"]
        prev = {9: 8, 10: 9, 11: 10, 12: 11, 1: 12, 2: 1, 3: 2}[r.m]
        now, nor = q.p[prev], q.normal[prev - 1]
        text = (f"You run a warehouse that stores a crop bought at harvest. Break-even price: 100. Current price: {100 * np.exp(now - q.cost):.0f}. Usual price at this time of year: {100 * np.exp(nor - q.cost):.0f}. "
                f"Your profit last season was {'worse' if q.last_margin < 0 else 'better'} than usual by {abs(q.last_margin) * 100:.0f}%. Your intake this season is {100 * np.exp(q.intake):.0f}% of normal. New harvest arrives in {7 - MONTHS.index(r.m) + 1} months. "
                "Compared with your usual pace, do you sell FASTER or SLOWER this month? Answer with one word.")
        a = m.create_chat_completion([{"role": "user", "content": text}], max_tokens=4, temperature=0.0)["choices"][0]["message"]["content"].strip().upper()
        rows.append({"crop": r.crop, "m": r.m, "answer": a, "says_fast": "FAST" in a, "was_fast": r.actual > cal})
    z = pd.DataFrame(rows)
    z.to_csv(D.W / "r11/agents_llm.csv", index=False)
    print(len(z), "답", z.answer.value_counts().to_dict(), "맞음 %.0f%%" % ((z.says_fast == z.was_fast).mean() * 100), "늘 한쪽이면 %.0f%%" % (max(z.was_fast.mean(), 1 - z.was_fast.mean()) * 100), "건당 %.1f초" % ((time.time() - t0) / len(z)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("tabular", "storage", "llm"), required=True)
    ap.add_argument("--model", default="/home/user/w/llm/qwen.gguf")
    a = ap.parse_args()
    {"tabular": tabular, "storage": storage, "llm": lambda: llm(a.model)}[a.part]()
