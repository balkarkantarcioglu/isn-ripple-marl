"""g10 deneyinde ikame stokunu, ürün yenilemeyi ve planlayıcının maliyet hesabını sınar."""

import copy
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tests"))

from isn_ripple.simulation.env import IsnSimulation  # noqa: E402

G10 = {("envanter", "ikame_stogu"): "ayri", ("uretim", "p_yenileme"): "hedefe_tamamla"}


def _g10(cfg):
    c = copy.deepcopy(cfg)
    for (b, k), v in G10.items():
        c.setdefault(b, {})[k] = v
    return c


@pytest.fixture(scope="module")
def g9():
    import run_campaign as RC
    return RC, RC.load_spec(str(ROOT / "configs" / "campaign" / "g9.yaml"))


def _scen(RC, spec, key):
    return _g10(RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == key)))


def test_replikasyon_g10():
    b = _g10(yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8")))
    r = [IsnSimulation(b, seed=42, disrupt_active=d, collaboration_active=c, tta=t).run()["demand_fulfillment"]
         for d, c, t in [(False, False, 0), (True, False, 0), (True, True, 0), (True, True, 14), (True, True, 28)]]
    assert r == [114, 78, 114, 114, 105]


@pytest.mark.parametrize("pol", ["B0", "B1", "B2"])
@pytest.mark.parametrize("scen,rule,seed", [("deterministic", "all_or_nothing", 0), ("empirical", "all_or_nothing", 0),
                                            ("empirical", "partial", 1), ("demand_only", "all_or_nothing", 7)])
def test_yorunge_dayatma_g10(pol, scen, rule, seed):
    """Geleceği bilen planlayıcı aynı yörünge için ortamla aynı maliyeti hesaplar."""
    from test_oracle_env import POLICIES, assert_trajectory_reproduced
    cfg = _g10(yaml.safe_load((ROOT / "configs" / "baseline_daily.yaml").read_text(encoding="utf-8")))
    cfg["stochasticity"] = scen
    cfg["karsilama"] = {"mode": rule}
    act, manual = POLICIES[pol]
    assert_trajectory_reproduced(cfg, act, manual, seed=seed)


@pytest.mark.parametrize("scen", ["det", "emp", "partial", "tta14"])
def test_dp_rl_ortamla_birebir_g10(g9, scen):
    from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
    RC, spec = g9
    cfg = _scen(RC, spec, scen)
    res = solve_dp_rl_space(cfg)
    seeds = [0] if scen == "det" else range(10)
    for s in seeds:
        e = drive_env(res, cfg, seed=s)
        assert not e.get("state_mismatches"), (scen, s)
        if scen == "det":
            assert e["total_cost"] == pytest.approx(res.total, abs=1e-6)


def test_ortak_dp_rl_ortamla_birebir_g10(g9):
    from isn_ripple.baselines.dp_joint import drive_env_joint, solve_dp_rl_joint
    RC, spec = g9
    cfg = _scen(RC, spec, "hard1")
    res = solve_dp_rl_joint(cfg)
    for s in range(5):
        assert not drive_env_joint(res, cfg, seed=s).get("state_mismatches"), s


@pytest.mark.parametrize("scen", ["det", "emp", "hard2"])
def test_paylasmayanlar_ikame_stokundan_bagimsiz_g10(g9, scen):
    RC, spec = g9
    cfg = _scen(RC, spec, scen)
    ortak = copy.deepcopy(cfg)
    ortak["envanter"]["ikame_stogu"] = "ortak"
    pols = [RC._ref_policy("B0_noop"), RC._ref_policy("B2_greedy_substitute"),
            (RC._esik_policy("ikame", 2), True), (RC._esik_policy("ikame", "hep"), True)]
    for s in range(3):
        for fn, manual in pols:
            a = RC._episode_parallel(cfg, fn, s, "local", manual)
            b = RC._episode_parallel(ortak, fn, s, "local", manual)
            assert a["cost"] == b["cost"] and a["m1"] == b["m1"] and a["p"] == b["p"]


def test_urun_stoku_kalici_sifirda_kalmaz(g9):
    """Kesintiden sonra ortak malzemeyle ürün stokunun yenilenmesini sınar."""
    RC, spec = g9
    cfg = _scen(RC, spec, "emp")
    fn, manual = RC._ref_policy("B2_greedy_substitute")
    r = RC._episode_parallel(cfg, fn, 0, "local", manual)
    son = [p for p in r["p"][-5:]]
    assert all(x == [4, 4, 4] or min(x) > 0 for x in son)
