"""12차 연구: 가상 거래소의 장부와 방향, 실전 원장의 덧붙이기 규칙, 판정 함수. 원자료가 필요 없다."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

R12 = Path(__file__).parents[1] / "scripts/research/r12"
sys.path[:0] = [str(R12)]
import common12 as C


@pytest.fixture(scope="module")
def K():
    pytest.importorskip("numba")
    import calib12
    import market12

    market12.BASE = calib12.BASE
    return market12


@pytest.fixture(scope="module")
def ready(K):
    pars = {k: replace(K.BASE[k], **v["params"]) for k, v in json.loads((R12 / "params12.json").read_text()).items()}
    return {k: (p, *K.warm(p, 1)) for k, p in pars.items()}


SHOCK = [{}, {"harvest": 0.6}, {"harvest": 1.5}, {"demand": 1.3}, {"cost": 1.4}, {"impcap": 0.3}, {"gov": 0.2}]


@pytest.mark.parametrize("k", SHOCK)
def test_ledger(K, ready, k):
    """어떤 충격에도 물건과 돈이 새지 않고, 재고와 현금이 음수가 되지 않는다."""
    for p, s, ws in ready.values():
        r = K.run(p, 104, 3, 0, s, ws, **k)
        assert r["goods_error"] < 1e-9 and r["money_error"] < 1e-9
        assert r["min_stock"] >= -1e-9 and r["min_cash"] >= -1e-9
        assert np.isfinite(r["out"]).all()


def test_directions(K, ready):
    i = K.COL.index("price")
    for p, s, ws in ready.values():
        go = lambda **k: np.mean([K.run(p, 104, j, 0, s, ws, **k)["out"][:, i].mean() for j in range(12)])
        base = go()
        assert go(harvest=0.75) > base > go(harvest=1.25)
        assert go(demand=1.15) > base


def test_same_seed_same_market(K, ready):
    p, s, ws = next(iter(ready.values()))
    a, b = (K.run(p, 60, 7, 0, s, ws)["out"] for _ in range(2))
    assert np.array_equal(a, b)


def test_ledger_append_only(tmp_path):
    pytest.importorskip("lightgbm")
    try:
        import live12 as L
    except ImportError as e:  # 앞 차수의 자료를 읽는 모듈이 없을 때
        pytest.skip(str(e))
    p = tmp_path / "f.jsonl"
    assert L.append(p, [{"id": "a", "v": 1}, {"id": "b", "v": 2}], "id") == 2
    assert L.append(p, [{"id": "a", "v": 9}, {"id": "c", "v": 3}], "id") == 1
    R = L.read(p)
    L.check(R)
    assert [r["v"] for r in R] == [1, 2, 3]
    R[0]["v"] = 5
    with pytest.raises((AssertionError, ValueError, SystemExit)):
        L.check(R)


def test_view22_uses_trades_up_to_22():
    q = pd.DataFrame({"key": "x", "date": pd.to_datetime(["2026-08-20", "2026-08-21", "2026-08-24", "2026-09-22", "2026-09-23"])})
    q["on"] = q.date.dt.day
    v = C.view22(q)
    assert list(v.date.dt.strftime("%m-%d")) == ["08-21", "09-22"]


def test_holm_and_boot():
    assert np.allclose(C.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    lo, hi, p = C.boot(np.repeat(np.arange(40), 2), np.full(80, -1.0) + np.tile([0.1, -0.1], 40), 2000)
    assert lo < hi < 0 or np.isclose(lo, hi)
    assert p < 0.05
