"""참여자 행동을 맞히는 AI 비교. 관측으로 답을 아는 세 가지 질문에 규칙·통계·기계학습·강화학습·로컬 언어 모델이 확률로 답한다.

    python scripts/research/r12/bench12.py make                             # r12/bench_q.parquet(질문 180개와 배움 자료), 품목·연도는 숨긴다
    <언어 모델 환경>/bin/python scripts/research/r12/bench12.py llm qwen2.5-1.5b <gguf>   # r12/bench_llm_<이름>.parquet
    <TabPFN 환경>/bin/python scripts/research/r12/bench12.py pfn
    python scripts/research/r12/bench12.py score                            # bench12.csv, bench12_type.csv, bench12_mono.csv

질문  ship    양돈 농가 전체가 앞으로 30일 동안 하루 출하를 지난 30일보다 늘릴까
      retail  소매상이 앞으로 30일 평균 소매가를 지금보다 올릴까
      import  수입업체가 다음 달 수입량을 작년 같은 달보다 늘릴까
언어 모델은 A·B 두 글자의 확률을 바로 읽고, 보기 순서를 바꿔 두 번 물어 평균한다. 글을 길게 쓰게 하지 않으므로 같은 질문에는 늘 같은 답이 나온다.
"""

from __future__ import annotations

import glob
import os
import resource
import sys
import time

import numpy as np
import pandas as pd
from common12 import OUT, W

F = {"ship": ["trend", "yoy", "ly", "open", "price30", "price90", "fest"], "retail": ["ret30", "whole7", "whole30", "gap", "ly", "fest"], "import": ["rec", "yoy1", "rel", "cost", "stock", "margin"]}


def make() -> None:
    import behav12 as B
    from common12 import RAW
    from live12_model import wide

    px = wide(RAW / "ekape_auction_recent/pork", "pork")
    t = B.table(px.heads, px.price, False)
    a = pd.DataFrame({"kind": "ship", "date": t.index, "known": t.index + pd.Timedelta(days=31), "hit": (t.y30 > t.r30 + 0.0).astype(float).where(t.y30.notna()), "trend": t.trend30, "yoy": t.yoy, "ly": t.ly30, "open": t.open30, "price30": t.p30, "price90": t.p90, "fest": t.fest30})
    a = a[t.open_today.to_numpy()]
    m = pd.read_parquet(OUT / "behav_margin.parquet")
    rr = pd.read_parquet(OUT / "bench_retail.parquet")
    b = rr.assign(kind="retail", known=rr.date + pd.Timedelta(days=32), hit=(rr.y > rr.r).astype(float).where(rr.y.notna()), ret30=rr.s30, whole7=rr.w7, whole30=rr.w30, gap=rr.gap90)[["kind", "key", "date", "known", "hit", "ret30", "whole7", "whole30", "gap", "ly", "fest"]]
    c = pd.read_parquet(W / "r11/behav_head_pred.parquet")
    c = c[(c.target == "imports") & (c.h == 1)]
    c = pd.DataFrame({"kind": "import", "date": c.origin, "known": c.known, "hit": (c.actual > c.ly).astype(float).where(c.actual.notna()), "rec": c.rec, "yoy1": c.last1, "rel": c.rel_imp, "cost": c.imp_cost, "stock": c.si, "margin": c.margin})
    d = pd.concat([a, b, c], ignore_index=True)
    d = d[d.hit.notna()]
    d["test"] = 0
    rng = np.random.default_rng(12)
    for k, g in d[d.date >= "2022-01-01"].groupby("kind"):
        g = g[g.date.dt.day <= 22] if k == "ship" else g
        if k == "retail":
            g = g[g.key.isin(["깐마늘", "양파", "삼겹살", "한우 등심"])]
        g = g.assign(mm=g.date.dt.to_period("M"))
        one = g.loc[[rng.choice(v) for v in g.groupby("mm").groups.values()]]                # 달마다 하나씩
        d.loc[one.index[:60], "test"] = 1
    d.reset_index(drop=True).to_parquet(OUT / "bench_q.parquet")
    print(d.groupby("kind").agg(n=("hit", "size"), test=("test", "sum"), rate=("hit", "mean")), d[d.test == 1].groupby("kind").hit.mean())


pc = lambda v: "모름" if not np.isfinite(v) else f"{np.expm1(v) * 100:+.1f}%"


def text(r, hist: list | None = None) -> str:
    if r.kind == "ship":
        s = f"상황: 한 나라의 양돈 농가들이 도매시장에 돼지를 출하한다.\n- 하루 출하량: 지난 30일 평균은 그 앞 60일 평균보다 {pc(r.trend)}, 작년 같은 때보다 {pc(r.yoy)}\n- 작년 이맘때에는 뒤이은 30일의 하루 출하량이 {pc(r.ly)} 변했다\n- 도매가격: 한 달 사이 {pc(r.price30)}, 최근 90일 평균보다 {pc(r.price90)}\n- 다음 명절까지 {'두 달 이상' if r.fest >= 60 else f'{int(r.fest)}일'}\n질문: 앞으로 30일의 하루 출하량은 지난 30일보다 늘어날까?"
    elif r.kind == "retail":
        s = f"상황: 소매점들이 한 식료품의 판매가격을 정한다.\n- 소매가격: 최근 한 달 {pc(r.ret30)}\n- 도매가격: 최근 일주일 {pc(r.whole7)}, 최근 한 달 {pc(r.whole30)}\n- 소매 마진(소매가 ÷ 도매가)은 최근 석 달 평균보다 {pc(r.gap)}\n- 작년 이맘때에는 뒤이은 30일의 소매가격이 {pc(r.ly)} 변했다\n- 다음 명절까지 {int(r.fest)}일\n질문: 앞으로 30일의 평균 소매가격은 지금보다 오를까?"
    else:
        s = f"상황: 축산물 수입업체들이 다음 달 들여올 양을 정한다.\n- 수입량: 최근 석 달은 작년 같은 때보다 {pc(r.rec)}, 바로 지난달은 {pc(r.yoy1)}\n- 국내 도매가격 ÷ 수입 가격은 평년보다 {pc(r.rel)}\n- 원화로 바꾼 수입 단가는 평년보다 {pc(r.cost)}\n- 수입품 재고는 평년보다 {pc(r.stock)}\n질문: 다음 달 수입량은 작년 같은 달보다 늘어날까?"
    if hist:
        s += "\n참고: 가장 최근에 결과가 나온 비슷한 질문들의 실제 답은 " + ", ".join("예" if h else "아니오" for h in hist) + "였다."
    return s


def llm(name: str, path: str) -> None:
    from jinja2 import Environment
    from llama_cpp import Llama

    t0 = time.time()
    M = Llama(path, n_ctx=1024, n_threads=int(os.environ.get("THREADS", 4)), n_batch=512, verbose=False, logits_all=False)
    load = time.time() - t0
    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: ""
    env.globals["strftime_now"] = lambda f: "2026-12-30"
    tpl = env.from_string(M.metadata["tokenizer.chat_template"])
    ids = {c: M.tokenize(c.encode(), add_bos=False, special=False)[-1] for c in "AB"}

    def ask(*qs: str) -> tuple[list[float], float]:
        """질문마다 A/B 순서를 바꿔 두 번 물은 '예'의 로짓. 모든 물음의 같은 앞부분은 한 번만 계산하고 그 상태에서 이어 간다."""
        t1, T, sg = time.time(), [], []
        for q in qs:
            for a, b in (("예", "아니오"), ("아니오", "예")):
                msg = [{"role": "user", "content": f"너는 시장 참여자의 행동을 예측하는 분석가다. 상황을 읽고 A와 B 가운데 더 그럴듯한 것을 고른다. 글자 하나로만 답한다.\n\n{q}\nA. {a}\nB. {b}"}]
                s = tpl.render(messages=msg, add_generation_prompt=True, enable_thinking=False, bos_token="", eos_token="")
                if s.rstrip().endswith("<think>"):
                    s = s.rstrip() + "\n\n</think>\n\n"
                T.append(M.tokenize(s.encode(), add_bos=True, special=True))
                sg.append(1 if a == "예" else -1)
        k = 0
        while k < min(map(len, T)) - 1 and all(t[k] == T[0][k] for t in T):
            k += 1
        M.reset()
        M.eval(T[0][:k])
        st, z = M.save_state(), []
        for t, g in zip(T, sg):
            M.load_state(st)
            M.eval(t[k:])
            v = np.ctypeslib.as_array(M._ctx.get_logits(), shape=(M.n_vocab(),)).copy()    # logits_all=False이면 M.scores는 채워지지 않는다
            z.append(g * (v[ids["A"]] - v[ids["B"]]))
        return [float(np.mean(z[2 * i : 2 * i + 2])) for i in range(len(qs))], time.time() - t1

    d = pd.read_parquet(OUT / "bench_q.parquet")
    q, out = d[d.test == 1].sort_values(["kind", "date"]), []
    q = q.iloc[:: int(os.environ.get("EVERY", 1))]                                       # 큰 모델은 하나 걸러 하나(견줄 때는 겹치는 질문만 따로 채점)
    for r in q.itertuples():
        past = d[(d.kind == r.kind) & (d.known < r.date)].sort_values("known")
        past = past[past.key == r.key] if r.kind == "retail" else past
        h = [int(v) for v in past.groupby(past.date.dt.to_period("M")).hit.last().tail(3)]
        mem = os.environ.get("MEMORY", "1") == "1"
        zz, sec = ask(text(r), *([text(r, h)] if mem else []))
        z, z2 = zz[0], zz[1] if mem else np.nan
        if len(out) % 20 == 0:
            print(name, len(out), round(sec, 1), flush=True)
        out.append({"id": r.Index, "model": name, "logit": z, "logit_mem": z2, "sec": sec})
    r = pd.DataFrame(out)
    assert r.logit.std() > 0, "언어 모델의 로짓이 모두 같다: 읽는 자리를 확인할 것"
    base = {k: q[q.kind == k][F[k]].median() for k in F}
    mono = []
    for k, col, want in (("retail", "whole30", 1), ("retail", "gap", -1), ("import", "rel", 1), ("import", "cost", -1), ("import", "stock", -1), ("ship", "yoy", 1), ("ship", "ly", 1)):
        for v in (-0.3, -0.15, 0.0, 0.15, 0.3):
            s = base[k].copy().astype(object)
            s[col] = v
            s["kind"] = k
            mono.append({"model": name, "kind": k, "col": col, "want": want, "v": v, "logit": ask(text(pd.Series(s)))[0][0]})
    again = [ask(text(x))[0][0] for x in list(q.itertuples())[:10]]
    r["repeat_gap"] = float(np.abs(np.array(again) - r.logit.to_numpy()[:10]).max())
    r["load_sec"], r["ram_gb"], r["file_gb"] = load, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, os.path.getsize(path) / 1e9
    r.to_parquet(OUT / f"bench_llm_{name}.parquet")
    pd.DataFrame(mono).to_csv(OUT / f"bench_mono_{name}.csv", index=False)
    print(name, r.sec.mean(), r.ram_gb.iloc[0])


def blocks(d: pd.DataFrame):
    """질문의 해마다 1월 1일 전에 답이 나온 줄로 배운다."""
    for k in F:
        for y in range(2022, 2027):
            st = pd.Timestamp(y, 1, 1)
            a, z = d[(d.kind == k) & (d.known < st)], d[(d.kind == k) & (d.test == 1) & (d.date.dt.year == y)]
            if len(z):
                yield k, a, z


def pfn() -> None:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    d, out = pd.read_parquet(OUT / "bench_q.parquet"), []
    for k, a, z in blocks(d):
        a = a.iloc[:: max(1, len(a) // 1500)]
        t0 = time.time()
        m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", n_estimators=4, random_state=12, ignore_pretraining_limits=True).fit(a[F[k]].to_numpy(float), a.hit.to_numpy(int))
        p = m.predict_proba(z[F[k]].to_numpy(float))[:, 1]
        out.append(pd.DataFrame({"id": z.index, "model": "TabPFN v2", "p": p, "sec": (time.time() - t0) / len(z)}))
    pd.concat(out).to_parquet(OUT / "bench_ml_pfn.parquet")


def ml() -> pd.DataFrame:
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    d, out = pd.read_parquet(OUT / "bench_q.parquet"), []
    for k, a, z in blocks(d):
        x, X = a[F[k]], z[F[k]]
        mu, sd = x.mean(), x.std().replace(0, 1)
        q = lambda v: ((v - mu) / sd).clip(-4, 4).fillna(0).to_numpy()
        rule = {"ship": z.get("ly"), "retail": z.get("whole30"), "import": z.get("rec")}[k]
        P = {"규칙(한 줄)": np.where(rule > 0, 0.65, 0.35), "늘 발생률": np.full(len(z), a.hit.mean())}
        P["로지스틱"] = LogisticRegression(alpha=0.01, max_iter=300).fit(q(x), a.hit).predict_proba(q(X))[:, 1]
        P["LightGBM"] = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=7, min_child_samples=max(10, len(a) // 60), subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1, num_threads=1, random_state=12).fit(x, a.hit).predict_proba(X)[:, 1]
        w, rng = np.zeros((2, q(x).shape[1] * 2 + 1)), np.random.default_rng(12)       # 강화학습: 답을 고르고 맞으면 +1, 틀리면 -1을 받는 상황별 밴딧(엡실론 탐욕)
        phi = lambda v: np.column_stack([np.ones(len(v)), v, np.abs(v)])
        H, hit = phi(q(x)), a.hit.to_numpy(int)
        n = 0
        for _ in range(max(1, 20000 // len(a))):
            for i in range(len(H)):
                n += 1
                s = w @ H[i]
                c = rng.integers(2) if rng.random() < max(0.05, 1 - n / 5000) else int(s[1] > s[0])
                w[c] += 0.02 / (1 + n / 10000) * ((1.0 if c == hit[i] else -1.0) - s[c]) * H[i] / 3
        s = phi(q(X)) @ w.T
        P["강화학습(밴딧)"] = 1 / (1 + np.exp(-2 * (s[:, 1] - s[:, 0])))
        out += [pd.DataFrame({"id": z.index, "model": m, "p": p, "sec": 0.0}) for m, p in P.items()]
    r = pd.concat(out)
    return r.assign(ram_gb=0.3)


def score() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score

    d = pd.read_parquet(OUT / "bench_q.parquet")
    q = d[d.test == 1][["kind", "date", "hit"]].sort_values("date")
    R = [ml()]
    if (OUT / "bench_ml_pfn.parquet").exists():
        R.append(pd.read_parquet(OUT / "bench_ml_pfn.parquet"))
    for f in sorted(glob.glob(str(OUT / "bench_llm_*.parquet"))):
        z = pd.read_parquet(f)
        s = lambda v: 1 / (1 + np.exp(-np.clip(v, -20, 20)))
        R.append(z.assign(p=s(z.logit)))
        if z.logit_mem.notna().any():
            R.append(z.assign(p=s(z.logit_mem), model=z.model + " + 지난 답 3개"))
    r = pd.concat(R).merge(q, left_on="id", right_index=True)
    lt = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    half = q.date.median()
    P = r.pivot_table(index="id", columns="model", values="p").join(q)
    best = [m for m in P if any(m.startswith(x) for x in ("qwen", "gemma", "exaone")) and "지난" not in m]
    if best:                                                                          # 하이브리드: 앞 절반 질문에서 고른 언어 모델 하나 + LightGBM, 뒤 절반에서만 채점
        a, z = P[P.date <= half], P[P.date > half]
        b = max(best, key=lambda m: roc_auc_score(a.hit[a[m].notna()], a[m].dropna()))
        a, z = a.dropna(subset=[b]), z.dropna(subset=[b])
        x = lambda t: np.column_stack([lt(t["LightGBM"]), lt(t[b])])
        h = LogisticRegression(alpha=0.1).fit(x(a), a.hit).predict_proba(x(z))[:, 1]
        l1 = LogisticRegression(alpha=0.1).fit(x(a)[:, :1], a.hit).predict_proba(x(z)[:, :1])[:, 1]
        hy = {"언어 모델": b, "n": len(z), "hybrid_auc": roc_auc_score(z.hit, h), "hybrid_brier": brier_score_loss(z.hit, h), "lgb_auc": roc_auc_score(z.hit, l1), "lgb_brier": brier_score_loss(z.hit, l1)}
        pd.DataFrame([hy]).to_csv(OUT / "bench12_hybrid.csv", index=False)
        print(hy)
    half_ids = set(q.sort_values(["kind", "date"]).index[::2])                              # 모든 모델이 답한 절반 질문
    rows, typ, rng = [], [], np.random.default_rng(12)
    for m, g in r.groupby("model", sort=False):
        ok = (g.p > 0.5) == (g.hit == 1)
        cal = np.full(len(g), np.nan)                                                   # 확률을 두 겹으로 다시 맞춘 Brier(언어 모델의 치우침을 빼고 봄)
        z = lt(g.p).to_numpy()
        i = (g.date > half).to_numpy()
        for tr, te in ((~i, i), (i, ~i)):
            cal[te] = LogisticRegression(alpha=0.1).fit(z[tr, None], g.hit[tr]).predict_proba(z[te, None])[:, 1]
        bs = [ok.to_numpy()[rng.integers(0, len(ok), len(ok))].mean() for _ in range(1000)]
        rows.append({"model": m, "n": len(g), "accuracy": ok.mean() * 100, "acc_low": np.quantile(bs, 0.05) * 100, "acc_high": np.quantile(bs, 0.95) * 100, "auc": roc_auc_score(g.hit, g.p), "auc_mean_by_type": np.mean([roc_auc_score(x.hit, x.p) for _, x in g.groupby("kind")]), "brier": brier_score_loss(g.hit, g.p), "brier_refit": brier_score_loss(g.hit, cal), "same_answer_pct": max((g.p > 0.5).mean(), (g.p <= 0.5).mean()) * 100, "spread": g.p.std(), "n_half": int(g.id.isin(half_ids).sum()), "auc_half": np.mean([roc_auc_score(x.hit, x.p) for _, x in g[g.id.isin(half_ids)].groupby("kind")]), "acc_half": ok[g.id.isin(half_ids)].mean() * 100, "sec": g.sec.mean(), "ram_gb": g.ram_gb.mean() if "ram_gb" in g else np.nan, "repeat_gap": g.repeat_gap.mean() if "repeat_gap" in g else 0})
        typ += [{"model": m, "kind": k, "n": len(x), "accuracy": ((x.p > 0.5) == (x.hit == 1)).mean() * 100, "auc": roc_auc_score(x.hit, x.p), "yes_rate": (x.p > 0.5).mean() * 100, "actual_yes": x.hit.mean() * 100} for k, x in g.groupby("kind")]
    B = pd.DataFrame(rows).sort_values("auc_mean_by_type", ascending=False)
    fs = glob.glob(str(OUT / "bench_mono_*.csv"))
    if fs:
        mo = pd.concat([pd.read_csv(f) for f in fs])
        s = mo.sort_values("v").groupby(["model", "kind", "col", "want"]).logit.agg(lambda v: np.corrcoef(np.arange(len(v)), v)[0, 1]).reset_index()
        s["right"] = s.logit * s.want > 0.5
        s.to_csv(OUT / "bench12_mono.csv", index=False)
        B = B.merge((s.groupby("model").right.mean() * 100).rename("rational_pct").reset_index(), on="model", how="left")
    B.to_csv(OUT / "bench12.csv", index=False)
    pd.DataFrame(typ).to_csv(OUT / "bench12_type.csv", index=False)
    print(B.round(3).to_string())
    print(pd.DataFrame(typ).pivot_table(index="model", columns="kind", values="auc").round(2))


if __name__ == "__main__":
    c = sys.argv[1]
    llm(*sys.argv[2:4]) if c == "llm" else {"make": make, "pfn": pfn, "score": score}[c]()
