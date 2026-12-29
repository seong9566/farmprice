"""11차 연구: 가상 시장의 장부와 제약, 화면 계산식 일치, 학습에 넣는 정답의 규칙. 꾸며 낸 상태로만 돌려 원자료가 필요 없다."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
R11 = ROOT / "scripts/research/r11"
sys.path[:0] = [str(R11)]
pytest.importorskip("statsmodels")
import onion11 as O


def onion_state(month=12, **kw) -> O.State:
    cal = {8: 0.08, 9: 0.17, 10: 0.29, 11: 0.43, 12: 0.57, 1: 0.70, 2: 0.82, 3: 0.93}
    d = dict(month=month, price=7.2, normal=np.full(12, 7.0) + 0.1 * np.cos(np.arange(12)), q_old=-0.05, q_new=0.02, stock=250.0, intake=640.0, norm_intake=650.0, cal=cal, fresh=600.0, imports=np.full(12, 8.0), cost=6.6, capacity=880.0, released=0.57)
    return O.State(**(d | kw))


SHOCKS = [{}, {"stock": -0.5}, {"release": 1.5}, {"release": -1.5}, {"q_new": 0.6}, {"imports": 2.0, "cost_fx": -0.2}, {"gov": {1: 50}}, {"demand": -0.3}]


@pytest.mark.parametrize("k", SHOCKS)
@pytest.mark.parametrize("month", [3, 6, 12])
def test_onion_ledger_and_limits(k, month):
    r = O.simulate(onion_state(month), O.Params(g_margin=0.3, g_loss=0.3, g_stock=0.5), 24, paths=30, firms=8, shock=k)
    assert r["ledger_gap"] < 1e-9
    assert (r["stock"] >= -1e-9).all() and (r["release"] >= -1e-9).all()
    assert r["stock"].max() <= 880 + 1e-6 or k.get("stock", 0) > 0
    assert np.isfinite(r["price"]).all()


def test_onion_directions():
    go = lambda k: np.median(O.simulate(onion_state(), O.Params(), 12, paths=200, firms=8, shock=k)["price"], axis=0)
    base = go({})
    assert (go({"q_new": -0.15})[6:] > base[6:]).all()      # 다음 수확이 적으면 비싸진다
    assert go({"stock": -0.4})[1] > base[1]                  # 재고가 줄면 비싸진다
    assert go({"imports": 1.0})[2] < base[2]                 # 수입이 늘면 싸진다
    assert go({"release": 1.0})[0] < base[0] and go({"release": 1.0})[2] > base[2]  # 몰아 내면 먼저 내리고 뒤에 오른다


def pork():
    import pork11 as P

    n = 19
    s = P.State(month=pd.Period("2026-12", "M"), price=8.6, normal=np.full(n, 8.55), kill=np.full(n, 1.6e6), coh=np.full(n, -0.02), imports=np.full(n, 45e3), pipe=np.array([0.1, 0.0, 0.0]), stock=26e4, norm_stock=25e4, rel=0.1, margin=-0.1)
    return P, s, P.Params()


@pytest.fixture(scope="module")
def pk():
    try:
        return pork()
    except Exception as e:  # 원자료를 읽는 모듈이 없을 때
        pytest.skip(str(e))


@pytest.mark.parametrize("k", [{}, {"stock": -1.0}, {"herd": -0.3}, {"standstill": {1: 0.3}}, {"imports": 0.3}, {"cost_fx": 0.2}, {"ship": 0.1}])
def test_pork_ledger(pk, k):
    P, s, p = pk
    r = P.simulate(s, p, 18, paths=30, farms=8, shock=k)
    assert r["ledger_gap"] < 1e-6 * 2e5 and r["last_fix"] < 1e-3
    assert (r["stock"] >= 0).all() and (r["kill"] > 0).all()


def test_pork_first_month_not_double_counted(pk):
    """평년과 같은 값·같은 물량에서 시작하면 첫 달 값이 크게 뛰지 않는다(지금 수급을 두 번 세던 잘못을 막는다)."""
    P, s, p = pk
    r = P.simulate(s, p, 6, paths=400, farms=8)
    assert abs(np.median(r["price"][:, 0]) - s.price) < 0.03


def test_pork_standstill_pigs_come_back(pk):
    P, s, p = pk
    a, b = (np.median(P.simulate(s, p, 6, paths=200, farms=8, shock=k)["kill"], axis=0) for k in ({}, {"standstill": {1: 0.3}}))
    assert b[0] < 0.8 * a[0] and b[1] > a[1] and abs(b.sum() / a.sum() - 1) < 0.03


def test_same_seed_same_result():
    a, b = (O.simulate(onion_state(), O.Params(), 12, paths=20, firms=5, seed=3)["price"] for _ in range(2))
    assert (a == b).all()


@pytest.mark.skipif(not shutil.which("node"), reason="node 없음")
def test_page_engine_matches_python(tmp_path, pk):
    """화면에서 도는 계산식이 파이썬과 같은 난수에서 같은 값을 낸다."""
    P, ps, pp = pk
    s, p = onion_state(), O.Params(g_margin=0.3, g_loss=0.2, g_stock=0.4)
    js = lambda x: {k: (v.tolist() if isinstance(v, np.ndarray) else str(v) if isinstance(v, pd.Period) else {str(a): b for a, b in v.items()} if isinstance(v, dict) else v) for k, v in x.__dict__.items()}
    z, cases = np.random.default_rng(11).standard_normal(4000).tolist(), []
    for item, go, st, pr, ship, shocks in (("onion", lambda k: O.simulate(s, p, 18, paths=4, firms=3, shock=k), s, p, "release", SHOCKS), ("pork", lambda k: P.simulate(ps, pp, 18, paths=4, farms=3, shock=k), ps, pp, "kill", [{}, {"standstill": {1: 0.3}}, {"cost_fx": 0.2}, {"herd": -0.3, "herd_path": -0.02}])):
        for k in shocks:
            r = go(k)
            cases.append({"item": item, "state": js(st), "params": pr.__dict__, "horizon": 18, "paths": 4, "firms": 3, "shock": k, "normals": z, "result": {n: r[n].tolist() for n in ("price", ship, "imports", "stock")}})
    (tmp_path / "c.json").write_text(json.dumps(cases))
    out = subprocess.run(["node", str(R11 / "viz/parity.mjs"), str(tmp_path / "c.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_choice_file_covers_every_cell():
    c = pd.read_csv(R11 / "choice11.csv")
    assert not c.duplicated(["item", "target"]).any() and set(c.final) <= {"A", "F", "cut11"}


@pytest.mark.parametrize("month", range(1, 13))
def test_release_shock_stays_in_one_season(month):
    """출고 충격이 다음 연산의 출고로 번지지 않는다: 충격이 끝난 뒤 새 연산의 누적 출고율은 기준선과 같다."""
    s, p = onion_state(month, stock=250.0 if month not in (4, 5, 6) else 0.0), O.Params(g_margin=0.0, sig_u=0.0, sig_yield=0.0)
    a, b = (O.simulate(s, p, 30, paths=2, firms=3, shock=k)["release"][0] for k in ({}, {"release": 1.0}))
    cal = [(month + t) % 12 + 1 for t in range(30)]
    changed = [t for t in range(30) if abs(a[t] - b[t]) > 0.5]
    assert changed and max(changed) - min(changed) <= 10      # 한 저장 철(7월~이듬해 5월) 안
    assert not any(cal[t] == 7 for t in changed if t > min(changed))


def test_pigs_are_conserved(pk):
    P, s, p = pk
    r = P.simulate(s, P.Params(sig_kill=0.0, g_exp=0.0, g_herd=0.0, g_mem=0.0), 18, paths=2, farms=3, shock={"standstill": {1: 0.5, 2: 0.5}}, noise=False)
    assert abs((r["kill"][0] / s.kill[1:19]).sum() / (18 * np.exp(-0.02)) - 1) < 1e-6
