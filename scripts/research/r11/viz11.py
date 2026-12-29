"""연구용 화면을 만든다. 상태와 실제 가격을 뽑아 viz/page.html에 넣는다. 웹 서비스(web/)와는 따로다.

    python scripts/research/r11/viz11.py --out <화면.html>          # 화면(상태는 반올림해서 넣는다)
    python scripts/research/r11/viz11.py --parity <parity.json>     # node viz/parity.mjs parity.json 으로 화면 계산식을 확인

협회·월보의 재고 원값은 넣지 않는다. 재고와 도축, 수입은 두 자리로 반올림한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data11 as D
import onion11 as O
import onionfc11 as F
import pork11 as P
import scenario11 as S

HERE, H = Path(__file__).parent, 18


def sig(x, n=2):
    return float(f"{float(x):.{n}g}")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    return round(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else str(o) if isinstance(o, pd.Period) else o


def state(item: str, o: pd.Timestamp):
    if item == "onion":
        s, p = F.state_at(o), F.params_at(o, rho=0.8, kappa=0.3)
        for n in ("stock", "intake", "norm_intake", "fresh", "capacity"):
            setattr(s, n, sig(getattr(s, n)))
        s.imports = np.array([sig(v) for v in s.imports])
        s.cal = {k: round(v, 2) for k, v in s.cal.items()}
    else:
        s, p = P.state_at(o, H), P.params_at(o)
        s.stock, s.norm_stock = sig(s.stock), sig(s.norm_stock)
        s.kill, s.imports = np.array([sig(v, 3) for v in s.kill]), np.array([sig(v) for v in s.imports])
    return clean(asdict(s)), clean(asdict(p)), s, p


def parity(path: Path) -> None:
    cases = []
    for o in ("2019-06-30", "2022-04-30", "2024-05-31", "2026-12-28"):
        o = pd.Timestamp(o)
        for item in ("onion", "pork"):
            js, jp, _, _ = state(item, o)
            paths, firms = 5, 4
            s = O.State(**(js | {"normal": np.array(js["normal"]), "imports": np.array(js["imports"]), "cal": {int(k): v for k, v in js["cal"].items()}})) if item == "onion" else P.State(**(js | {"month": pd.Period(js["month"], "M")} | {n: np.array(js[n]) for n in ("normal", "kill", "coh", "imports", "pipe")}))
            if item == "onion":
                go = lambda k: O.simulate(s, O.Params(**jp), H, paths=paths, firms=firms, seed=11, shock=k)
            else:
                go = lambda k: P.simulate(s, P.Params(**jp), H, paths=paths, farms=firms, seed=11, shock=k)
            for k in [{}] + [v[0] for v in (S.onion() if item == "onion" else S.pork()).values()]:
                r = go(k)
                cases.append({"item": item, "state": js, "params": jp, "horizon": H, "paths": paths, "firms": firms, "shock": clean2(k), "normals": np.random.default_rng(11).standard_normal(4000).tolist(), "result": {n: r[n].tolist() for n in ("price", "release" if item == "onion" else "kill", "imports", "stock")}})
    path.write_text(json.dumps(cases))
    print(len(cases), "가지 경우")


def clean2(k):
    return {a: ({str(x): float(y) for x, y in v.items()} if isinstance(v, dict) else float(v)) for a, v in k.items()}


def page(out: Path) -> None:
    data = {"horizon": H, "items": {}}
    dates = [pd.Timestamp(f"{y}-{d}") for y in range(2018, 2027) for d in ("06-30", "12-31")]
    dates[-1] = pd.Timestamp("2026-12-28")
    price = {"onion": F.month_price(), "pork": np.log(np.exp(P._daily()).groupby(P._daily().index.to_period("M")).mean())}
    src = {"onion": "head_onion", "pork": "head_pork"}
    for item in ("onion", "pork"):
        h = pd.read_parquet(D.W / f"r11/{src[item]}.parquet")
        h = h[h.on != 22].assign(m=lambda x: pd.PeriodIndex(x.origin, freq="M"))
        full = price[item][price[item].index < pd.Period("2026-12", "M")]
        starts = []
        for o in dates:
            js, jp, _, _ = state(item, o)
            js.pop("seen", None)
            m = o.to_period("M")
            fc = h[h.m == m].drop_duplicates("k")
            starts.append({"date": str(o.date()), "state": js, "params": jp, "past": [[str(i), round(float(np.exp(v)))] for i, v in full[m - 12:m].items()], "actual": [round(float(np.exp(full[m + t]))) if m + t in full.index else None for t in range(1, H + 1)], "r10": {int(k): round(float(np.exp(v))) for k, v in zip(fc.k, fc.A)}})
        data["items"][item] = {"starts": starts, "scenarios": [{"name": n, "shock": clean2(k), "basis": w} for n, (k, w) in (S.onion() if item == "onion" else S.pork()).items()]}
    q = pd.read_csv(D.W / "r11/head_models.csv")
    data["scores"] = json.loads(q[q.item.isin(["onion", "pork"])].to_json(orient="records", force_ascii=False))
    js = (HERE / "viz/engine.js").read_text(encoding="utf8").replace("export function", "function")
    t = (HERE / "viz/page.html").read_text(encoding="utf8").replace("/*ENGINE*/", js).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    out.write_text(t, encoding="utf8")
    print(out, len(t) // 1000, "KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--parity", type=Path)
    a = ap.parse_args()
    if a.parity:
        parity(a.parity)
    if a.out:
        page(a.out)
