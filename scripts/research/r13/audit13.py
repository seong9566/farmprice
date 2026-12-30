"""미래 정보 유출 검사: 자른 날 뒤의 정답과 자료를 엉터리로 바꿔도 그 앞의 예측이 한 자리도 달라지지 않아야 한다.

    python scripts/research/r13/audit13.py [final learn regime memory agents spike failure]     # audit13_leak.csv
"""

from __future__ import annotations

import sys

import experts13 as E
import final13 as F
import learn13 as L
import numpy as np
import pandas as pd
from common13 import OUT

CUTS = [pd.Timestamp("2022-07-01"), pd.Timestamp("2024-07-01")]
RNG = np.random.default_rng(99)


def row(part: str, cut, a, b, extra: str = "") -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) | np.isfinite(b)
    d = np.abs(np.nan_to_num(a[ok], nan=-9.0) - np.nan_to_num(b[ok], nan=-9.0))
    return {"part": part, "cut": str(cut.date()), "n_before": int(ok.sum()), "changed": int((d > 1e-9).sum()), "max_change": float(d.max()) if len(d) else 0.0, "note": extra}


def final() -> list[dict]:
    """통합 결합: 자른 날 뒤에 공개되는 정답을 섞고, 자른 날 뒤 줄의 전문가 예측도 바꾼다."""
    m, out = E.pool(), []
    for name in ("NM", "D30", "D7"):
        g0 = F.rows(m, name)
        for item in ("pear", "pork"):
            g = g0[g0["item"] == item].reset_index(drop=True)
            base, cols, _ = F.cands(g, name)
            for cut in CUTS:
                h = g.copy()
                late = h.known >= cut
                h.loc[late, "actual"] = h.actual[late] + RNG.normal(0, 0.5, int(late.sum()))
                h.loc[h.date >= cut, cols] = h.loc[h.date >= cut, cols] + 0.3
                c, _, _ = F.cands(h, name)
                z = g.date < cut
                for k in ("S", "S+되먹임"):
                    out.append(row(f"통합 결합 {name} {item} {k}", cut, base[k][z], c[k][z], f"뒤에서 바뀐 줄 {int((np.abs(np.asarray(base[k][~z]) - np.asarray(c[k][~z])) > 1e-9).sum())}"))
        for item in ("pear",):
            g = g0[g0["item"] == item].sort_values("date").reset_index(drop=True)
            if name != "NM":
                continue
            g["state"] = E.regimes(g)
            cols = E.cols_of(g, False)
            for how, par in (("inv", {"half": 24, "pow": 4}), ("ewa", {"half": 36, "eta": 10.0, "share": 0.1}), ("ucb", {"half": 36, "kappa": 1.0}), ("regime", {"half": 24, "pow": 2, "other": 0.3})):
                a = E.seq(g, cols, how, par)
                for cut in CUTS:
                    h = g.copy()
                    late = h.known >= cut
                    h.loc[late, "actual"] = h.actual[late] + 1.0
                    z = (g.date < cut).to_numpy()
                    out.append(row(f"전문가 무게({how})", cut, a[z], E.seq(h, cols, how, par)[z]))
    return out


def learn() -> list[dict]:
    """배우는 실험실의 릿지: 표를 바꿔 끼워 다시 배운다."""
    real, out = L.table, []
    base = L.ridge("m1")
    for cut in CUTS[:1]:
        def fake(t, cut=cut):
            d = real(t)
            late = (d.known >= cut) & d.y.notna()
            d.loc[late, "y"] = d.y[late] + RNG.normal(0, 0.5, int(late.sum()))
            z = d.date >= cut
            d[L.X] = d[L.X].astype(float)
            d.loc[z, L.X] = d.loc[z, L.X] * 1.5 + 0.1
            return d

        L.table = fake
        c = L.ridge("m1")
        L.table = real
        z = base.date < cut
        for k in ("해마다", "날마다", "최근 3년", "반감기 2년, 날마다"):
            out.append(row(f"릿지 {k}", cut, base[k][z], c[k][z]))
    return out


def regime() -> list[dict]:
    """실시간 상태: 자른 날 뒤의 특징을 뒤섞고 다시 맞춘다. 저장 자리는 임시 폴더로 바꾼다."""
    import tempfile
    from pathlib import Path

    import regime13 as G

    base, real, out = pd.read_parquet(OUT / "regime_onion.parquet"), G.feats, []
    g0 = real("onion")
    g1 = g0.copy()
    z = g1.index >= CUTS[0]
    g1.loc[z, G.F] = g1.loc[z, G.F].to_numpy()[RNG.permutation(int(z.sum()))] * 1.5
    keep = G.OUT
    G.feats, G.OUT = lambda item: g1.copy(), Path(tempfile.mkdtemp())
    G.fit("onion")
    b = pd.read_parquet(G.OUT / "regime_onion.parquet")
    G.feats, G.OUT = real, keep
    y = base.date < CUTS[0]
    return out + [row("시장 상태(실시간)", CUTS[0], base.p2[y], b.p2[y], f"사후 상태는 {int((base.post[y].to_numpy() != b.post[y].to_numpy()).sum())}일 달라짐(뒤를 보고 정하므로 당연)")]


def memory() -> list[dict]:
    """장기 기억: 자른 날 뒤의 정답과 특징을 바꿔도 그 앞에 찾은 닮은 때와 예측이 같아야 한다."""
    import memory13 as M

    real, a = M.table, pd.read_parquet(OUT / "memory_m1.parquet")
    cut = pd.Timestamp("2018-07-01")

    def fake(t):
        d = real(t)
        late = (d.known >= cut) & d.y.notna()
        d.loc[late, "y"] = d.y[late] + RNG.normal(0, 0.5, int(late.sum()))
        c = [x for x in M.C if x in d]
        d[c] = d[c].astype(float)
        z = d.date >= cut
        d.loc[z, c] = d.loc[z, c] * 1.7
        return d[d.date < "2018-09-01"].reset_index(drop=True)

    M.table = fake
    b = M.run("m1", ("onion",))
    M.table = real
    a = a[(a.key == "onion") & (a.date < cut)].reset_index(drop=True)
    b = b[b.date < cut].reset_index(drop=True)
    return [row("장기 기억(자기 품목)", cut, a.own, b.own, f"닮은 때 목록이 다른 날 {int((a.own_near != b.own_near).sum())}"), row("장기 기억(같은 부류)", cut, a["cat"], b["cat"])]


def agents() -> list[dict]:
    """가상 시장: 앞날의 출하를 바꿔도 그 전 주의 값이 같아야 하고, 나눠 돌려도 같아야 한다."""
    import market13 as K

    p, out = K.Par(), []
    s, ws = K.warm(p, 3, 3)
    h = np.ones(80)
    a = K.run(p, 80, 5, 0, s, ws, harvest=h)["out"]
    h2 = h.copy()
    h2[40:] = 0.5
    b = K.run(p, 80, 5, 0, s, ws, harvest=h2)["out"]
    c1 = K.run(p, 40, 5, 0, s, ws)
    c2 = K.run(p, 40, 5, 40, c1["state"], ws)["out"]
    d = pd.Timestamp("2000-01-01")
    return out + [row("가상 시장: 앞날 출하를 바꿈(그 전 40주)", d, a[:40].ravel(), b[:40].ravel(), f"뒤 40주에서 바뀐 값 {int((np.abs(a[40:, 0] - b[40:, 0]) > 1e-9).sum())}"), row("가상 시장: 40주씩 나눠 돌림", d, a[40:].ravel(), c2.ravel())]


def spike() -> list[dict]:
    """급등락: 저장된 표에서 학습에 쓴 정답의 공개일이 예측 해의 1월 1일보다 앞인지 직접 센다."""
    import spike13 as S

    f, out = S.table(7), []
    for y in (2022, 2025):
        st = pd.Timestamp(y, 1, 1)
        a = f[(f.known < st) & f.in_up.notna()]
        late = int((a.date + 7 * pd.Timedelta(days=1) >= st).sum())
        out.append({"part": "급등락 학습 줄의 목표일이 예측 해 앞인가", "cut": str(st.date()), "n_before": len(a), "changed": late, "max_change": float(late), "note": f"가장 늦은 목표일 {str((a.date.max() + 7 * pd.Timedelta(days=1)).date())}"})
    return out


def failure() -> list[dict]:
    import failure13 as X

    d, _ = X.load("NM")
    d = d[d["item"] == "apple"].reset_index(drop=True)
    a, out = E.feedback(d, d.r13.to_numpy(float), 12, 0.6), []
    for cut in CUTS:
        h = d.copy()
        late = h.known >= cut
        h.loc[late, "actual"] = h.actual[late] + 1.0
        z = (d.date < cut).to_numpy()
        out.append(row("실패 되먹임", cut, a[z], E.feedback(h, h.r13.to_numpy(float), 12, 0.6)[z]))
    return out


if __name__ == "__main__":
    want = sys.argv[1:] or ["final", "learn", "regime", "memory", "agents", "spike", "failure"]
    r = pd.DataFrame([x for w in want for x in globals()[w]()])
    p = OUT / f"audit13_leak_{'_'.join(want)[:40]}.csv"
    r.to_csv(p, index=False)
    print(r.to_string())
