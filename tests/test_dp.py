"""Serbest ve kısıtlı DP çözümlerini simülasyon ve referans politikalarla karşılaştırır."""

from __future__ import annotations

import copy
import pathlib

import pytest
import yaml

pulp = pytest.importorskip("pulp")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream  # noqa: E402
from isn_ripple.baselines.dp_central import (  # noqa: E402
    demand_pmf,
    simulate_policy,
    solve_dp_central,
)
from isn_ripple.baselines.dp_rl_space import (  # noqa: E402
    SUBSTITUTE,
    WAIT,
    drive_env,
    simulate_rl_policy,
    solve_dp_rl_space,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent

PINS = {
    "baseline_daily.yaml": {"oracle": 689.4, "nodisr": 612.0, "dp_rl": 1718.4,
                            "B0": 2634.0, "B1": 2360.4, "B2": 2364.0},
    "baseline.yaml": {"oracle": 684.0, "nodisr": 612.0, "dp_rl": 1814.4,
                      "B0": 2742.0, "B1": 2528.4, "B2": 2404.8},
}
EMPIRICAL_PINS = {"dp_serbest_expected": 1080.4, "dp_rl_expected": 1484.3}


def _cfg(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def daily():
    return _cfg("baseline_daily.yaml")


@pytest.fixture(scope="module")
def empirical(daily):
    c = copy.deepcopy(daily)
    c["stochasticity"] = "empirical"
    return c


@pytest.mark.parametrize("name", list(PINS))
def test_dp_serbest_esittir_milp(name):
    cfg = _cfg(name)
    r = solve_dp_central(cfg)
    assert r.total == pytest.approx(PINS[name]["oracle"], abs=1e-6)
    assert r.total == pytest.approx(build_env_oracle(cfg, disrupt=True, force_full=True)["total_cost"], abs=0.05)
    assert solve_dp_central(cfg, disrupt=False).total == pytest.approx(PINS[name]["nodisr"], abs=1e-6)
    assert solve_dp_central(cfg, ship_rule="free").total == pytest.approx(PINS[name]["oracle"], abs=1e-6)


@pytest.mark.parametrize("cap_inv, cap_order", [(8, 3), (10, 4), (14, 6)])
def test_dp_serbest_tavana_duyarsiz(daily, cap_inv, cap_order):
    assert solve_dp_central(daily, cap_inv=cap_inv, cap_order=cap_order).total == pytest.approx(689.4)


def test_dp_serbest_yorungesi_milpe_dayatilir(daily):
    r = solve_dp_central(daily)
    d = demand_stream(daily, 0)
    sim = simulate_policy(r, d)
    assert sim["total_cost"] == pytest.approx(689.4) and sim["df"] == 114 and sim["substitute_units"] == 57
    imp = build_env_oracle(daily, demand=d, fix_flows=sim["flows"])
    assert imp["status"] == "Optimal"
    assert imp["total_cost"] == pytest.approx(689.4, abs=0.05)


def test_dp_kismi_kural_deterministikte_ozdes():
    cfg = _cfg("baseline_daily_partial.yaml")
    assert solve_dp_central(cfg).total == pytest.approx(689.4)
    assert solve_dp_rl_space(cfg).total == pytest.approx(1718.4)


def test_dp_full_modda_tanimsiz(daily):
    c = copy.deepcopy(daily)
    c["stochasticity"] = "full"
    with pytest.raises(ValueError):
        demand_pmf(c)


@pytest.mark.parametrize("name", list(PINS))
def test_dp_rl_gecis_modeli_ortam_pinlerini_uretir(name):
    cfg = _cfg(name)
    rb = solve_dp_rl_space(cfg)
    d = demand_stream(cfg, 0)
    assert simulate_rl_policy(rb, d, fixed_action=WAIT)["total_cost"] == pytest.approx(PINS[name]["B0"])
    assert simulate_rl_policy(rb, d, fixed_action=SUBSTITUTE)["total_cost"] == pytest.approx(PINS[name]["B2"])
    for fa in (WAIT, SUBSTITUTE):
        e = drive_env(rb, cfg, fixed_action=fa)
        assert not e["state_mismatches"]


@pytest.mark.parametrize("name", list(PINS))
def test_dp_rl_politikasi_ortamda_birebir(name):
    cfg = _cfg(name)
    rb = solve_dp_rl_space(cfg)
    assert rb.total == pytest.approx(PINS[name]["dp_rl"])
    e = drive_env(rb, cfg)
    assert not e["state_mismatches"]
    assert e["total_cost"] == pytest.approx(PINS[name]["dp_rl"], abs=0.05)
    assert e["df"] == 114
    assert PINS[name]["oracle"] <= rb.total <= min(PINS[name]["B1"], PINS[name]["B2"])


def test_dp_ampirik_beklenen_deger_pinleri(empirical):
    assert solve_dp_central(empirical).total == pytest.approx(EMPIRICAL_PINS["dp_serbest_expected"], abs=0.05)
    assert solve_dp_rl_space(empirical).total == pytest.approx(EMPIRICAL_PINS["dp_rl_expected"], abs=0.05)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dp_ampirik_sandvic_ve_dayatma(empirical, seed):
    ra = solve_dp_central(empirical)
    rb = solve_dp_rl_space(empirical)
    d = demand_stream(empirical, seed)
    sa = simulate_policy(ra, d)
    imp = build_env_oracle(empirical, demand=d, fix_flows=sa["flows"])
    assert imp["status"] == "Optimal"
    assert imp["total_cost"] == pytest.approx(sa["total_cost"], abs=0.05)
    kahin = build_env_oracle(empirical, demand=d, disrupt=True)["total_cost"]
    assert kahin <= sa["total_cost"] + 1e-6
    e = drive_env(rb, empirical, seed=seed)
    assert not e["state_mismatches"]
    assert e["total_cost"] == pytest.approx(simulate_rl_policy(rb, d)["total_cost"], abs=0.05)
