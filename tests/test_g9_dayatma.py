"""Geleceği bilen planlayıcının g9 deneyindeki politika yörüngelerini ve maliyetlerini yeniden üretebildiğini sınar."""

from __future__ import annotations

import copy
import pathlib
import sys

import pytest

pulp = pytest.importorskip("pulp")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tests"))

import run_campaign as RC  # noqa: E402
from test_oracle_env import flows_from_trace  # noqa: E402

from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream  # noqa: E402
from isn_ripple.baselines.dp_central import solve_dp_central  # noqa: E402
from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402

SPEC = RC.load_spec(str(ROOT / "configs" / "campaign" / "g9.yaml"))


def _cfg(key: str) -> dict:
    return RC.scenario_config(SPEC, next(s for s in SPEC["scenarios"] if s["key"] == key))


# Testin deney çıktıları olmadan çalışabilmesi için seçilen eşikler burada tanımlanır.
ESIK = {("det", "B5"): 2, ("det", "B6"): 2, ("emp", "B5"): 2, ("emp", "B6"): 2,
        ("poisson", "B5"): 1, ("poisson", "B6"): 2, ("partial", "B5"): 3}


def _policy(name: str, scen: str):
    """Deneydeki politika işlevini ve iş birliği kararını kimin verdiğini döndürür."""
    if name == "B5":
        return RC._esik_policy("ikame", ESIK[(scen, "B5")]), True
    if name == "B6":
        return RC._esik_policy("hiyerarsi", ESIK[(scen, "B6")]), True
    return RC._ref_policy({"B0": "B0_noop", "B1": "B1_kural", "B2": "B2_greedy_substitute"}[name])


def rollout(cfg: dict, fn, manual: bool, seed: int) -> dict:
    """Politikanın kararlarına göre günlük stok ve akış kayıtlarını çıkarır."""
    env = IsnParallelEnv(copy.deepcopy(cfg), info_sharing="local", seed=seed, collab_manual=manual)
    assert env.step_days == 1
    obs, _ = env.reset(seed=seed)
    lost, orders, subs, shares = [], {}, {}, {}
    m = env.metrics
    orig_lost, orig_dem = m.record_lost_sale, m.record_demand

    def rec_lost(fid, order, units=None):
        lost.append((fid, int(order.placed_at), int(order.quantity if units is None else units)))
        orig_lost(fid, order, units=units)

    def rec_dem(order):
        orders[(order.customer_id, int(order.placed_at))] = int(order.quantity)
        orig_dem(order)

    m.record_lost_sale, m.record_demand = rec_lost, rec_dem

    def on_tr(ev):
        a, j = int(ev["day"]), ev["to"]
        if ev["substitute_qty"]:
            subs[(j, a)] = subs.get((j, a), 0) + int(ev["substitute_qty"])
        for k, v in ev["share_from"].items():
            shares[(k, j, a)] = shares.get((k, j, a), 0) + int(v)

    env.network.collaboration.on_transfer = on_tr
    inv, cost, info = {}, 0.0, {}
    while env.agents:
        obs, rew, _, _, info = env.step(fn(obs, env))
        cost += -next(iter(rew.values()))
        inv[env.t - 1] = [(f.m1_inventory, f.p_inventory) for f in env.network.factories]
    return dict(cost=round(cost, 1), inv=inv, lost=lost, orders=orders, subs=subs, shares=shares,
                df=next(iter(info.values()))["demand_fulfillment"])


def _dayat(cfg: dict, scen: str, pol: str, seed: int):
    fn, manual = _policy(pol, scen)
    tr = rollout(cfg, fn, manual, seed)
    c2 = dict(cfg)
    c2.setdefault("simülasyon", cfg["simulasyon"])
    fl = flows_from_trace(tr, c2)
    assert all(v >= 0 for v in list(fl["sup"].values()) + list(fl["prod"].values()))
    r = build_env_oracle(cfg, demand=tr["orders"], disrupt=True, fix_flows=fl)
    assert r["status"] == "Optimal", f"{pol}/{seed}: Verilen yörünge planlayıcının kısıtlarını karşılamıyor."
    assert r["total_cost"] == pytest.approx(tr["cost"], abs=0.05)
    assert r["df"] == tr["df"]
    return tr


PINS = {("det", 0, "B0"): 2634.0, ("det", 0, "B1"): 2322.6, ("det", 0, "B2"): 2364.0,
        ("det", 0, "B5"): 1815.6, ("det", 0, "B6"): 1788.6,
        ("emp", 0, "B0"): 2540.0, ("emp", 0, "B1"): 1945.6, ("emp", 0, "B2"): 1996.8,
        ("emp", 0, "B5"): 1980.2, ("emp", 0, "B6"): 1997.8,
        ("emp", 1, "B0"): 2665.0, ("emp", 1, "B1"): 2061.2, ("emp", 1, "B2"): 2133.8,
        ("emp", 1, "B5"): 1822.8, ("emp", 1, "B6"): 1895.6,
        ("poisson", 7, "B0"): 2435.0, ("poisson", 7, "B1"): 2122.4, ("poisson", 7, "B2"): 2251.0,
        ("poisson", 7, "B5"): 1868.2, ("poisson", 7, "B6"): 1846.0,
        ("partial", 1, "B0"): 2787.0, ("partial", 1, "B2"): 2133.8, ("partial", 1, "B5"): 1877.2}
CASES = ([("det", 0, p) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("emp", s, p) for s in (0, 1) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("poisson", 7, p) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("partial", 1, p) for p in ("B0", "B2", "B5")])


@pytest.mark.parametrize("scen,seed,pol", CASES)
def test_g9_yorunge_dayatma(scen, seed, pol):
    cfg = _cfg(scen)
    tr = _dayat(cfg, scen, pol, seed)
    assert {k: v for k, v in demand_stream(cfg, seed).items() if v > 0} == tr["orders"]
    assert tr["cost"] == pytest.approx(PINS[(scen, seed, pol)], abs=0.05)


def test_g9_det_serbest_dp_planlayici():
    cfg = _cfg("det")
    o = build_env_oracle(cfg, demand=demand_stream(cfg, 0), disrupt=True)
    assert solve_dp_central(cfg).total == pytest.approx(689.4, abs=0.05)
    assert o["total_cost"] == pytest.approx(689.4, abs=0.05)


def test_serbest_dp_kesinti_gunu_karari():
    """İş birliği penceresini bir gün geciktirmenin etkisini sınar."""
    det, emp = _cfg("det"), _cfg("emp")
    assert solve_dp_central(det, window_delay=1).total == pytest.approx(689.4, abs=1e-6)
    a, b = solve_dp_central(emp).total, solve_dp_central(emp, window_delay=1).total
    assert a == pytest.approx(1080.3678, abs=1e-3)
    assert b - a == pytest.approx(1.74, abs=1e-3)


def test_serbest_dp_tedarik_varis_sirasi():
    """Tedarik teslimatının müşteri siparişinden önce veya sonra işlenmesinin maliyete etkisini sınar."""
    from isn_ripple.baselines.dp_central import expected_breakdown
    det, emp = _cfg("det"), _cfg("emp")
    assert solve_dp_central(det, varis_siparisten_sonra=True).total == pytest.approx(689.4, abs=1e-6)
    a = solve_dp_central(emp)
    b = solve_dp_central(emp, varis_siparisten_sonra=True)
    assert a.total == pytest.approx(1080.3678, abs=1e-3)
    assert b.total == pytest.approx(1044.4953, abs=1e-3)
    for r in (a, b):
        assert expected_breakdown(r)["toplam"] == pytest.approx(r.total, abs=1e-3)
    lam0 = _cfg("lam0")
    assert (solve_dp_central(lam0, varis_siparisten_sonra=True).total
            - solve_dp_central(lam0).total) == pytest.approx(43.662, abs=1e-3)


def test_kampanya_dp_serbest_o_turu(tmp_path):
    """`dp_serbest_o` seçeneğinin ortamın olay sırasını kullandığını doğrular."""
    import pandas as pd
    spec = dict(SPEC)
    spec["_out"] = tmp_path
    for scen, kind, exp in (("det", "dp_serbest_o", 689.4), ("emp", "dp_serbest_o", 1044.4953),
                            ("emp", "dp_serbest", 1080.3678)):
        job = RC.Job("exact", 1, scen, kind, 0, f"exact/{scen}/{kind}_c000.parquet")
        RC.run_exact(spec, job)
        df = pd.read_parquet(tmp_path / job.out)
        assert (df["policy"] == kind).all()
        assert df["expected"].iloc[0] == pytest.approx(exp, abs=1e-3)
        if scen == "det":
            assert df["cost"].iloc[0] == pytest.approx(689.4, abs=1e-6)
    import json
    rep = json.loads((ROOT / "data" / "reports" / "dp_olay_sirasi.json").read_text(encoding="utf-8"))
    assert rep["senaryolar"]["emp"]["serbest_dp_ortam_sirasi"] == pytest.approx(1044.4953, abs=1e-3)
