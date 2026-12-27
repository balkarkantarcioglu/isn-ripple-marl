"""Firmalar aynı ikame kapasitesini kullandığında ortak DP çözümünü sınar.
Bir firmanın kullandığı kapasite aynı dönemde diğer firmalara kalan miktarı azaltır.
"""

from __future__ import annotations

import copy
import itertools
import os
import pathlib

import numpy as np
import pytest
import yaml

pulp = pytest.importorskip("pulp")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream  # noqa: E402
from isn_ripple.baselines.dp_central import solve_dp_central  # noqa: E402
from isn_ripple.baselines.dp_joint import (  # noqa: E402
    _apply_action,
    _joint_day,
    drive_env_joint,
    simulate_central_joint,
    simulate_rl_joint,
    solve_dp_central_joint,
    solve_dp_rl_joint,
    substitute_budget,
)
from isn_ripple.baselines.dp_rl_space import SUBSTITUTE, WAIT, solve_dp_rl_space  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
PINS_HARD1_DET = {"B0": 2634.0, "B2": 2350.6, "dp_rl_joint": 2218.8, "dp_serbest_joint": 1463.0}


def _cfg(name: str, stoch: str | None = None) -> dict:
    c = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
    if stoch:
        c["stochasticity"] = stoch
    return c


def _n_firms(cfg: dict, n: int) -> dict:
    c = copy.deepcopy(cfg)
    c["topoloji"]["n_firms"] = n
    c["topoloji"]["n_markets"] = n
    return c


@pytest.fixture(scope="module")
def hard1():
    return _cfg("baseline_daily_hard1.yaml")


@pytest.fixture(scope="module")
def rl_hard1(hard1):
    return solve_dp_rl_joint(hard1)


def test_butce_fizigi_sabit_aksiyon_ortam_pinleri(hard1, rl_hard1):
    assert substitute_budget(hard1) == 1
    d = demand_stream(hard1, 0)
    assert simulate_rl_joint(rl_hard1, d, fixed_action=SUBSTITUTE)["total_cost"] == pytest.approx(PINS_HARD1_DET["B2"])
    assert simulate_rl_joint(rl_hard1, d, fixed_action=WAIT)["total_cost"] == pytest.approx(PINS_HARD1_DET["B0"])
    for fa in (WAIT, SUBSTITUTE):
        e = drive_env_joint(rl_hard1, hard1, fixed_action=fa)
        assert not e["state_mismatches"]
        assert e["total_cost"] == pytest.approx(simulate_rl_joint(rl_hard1, d, fixed_action=fa)["total_cost"])


def test_butce_firma_onceligi_ortak_durum(hard1):
    """Bir firmanın aldığı miktar diğer firmaların taleplerine de bağlıdır."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    def run(actor):
        env = IsnParallelEnv(hard1, seed=0, collab_manual=True)
        env.reset(seed=0)
        done = False
        while not done:
            _, _, _, _, _ = env.step({a: actor(a) for a in env.agents})
            done = not env.agents
        return env.network.collaboration.substitute_units, env.network.factories[0].m1_inventory

    all_sub, _ = run(lambda a: 3)
    only0, _ = run(lambda a: 3 if a == "firm_0" else 0)
    assert all_sub == 18 and only0 <= 18
    assert only0 >= 1


@pytest.mark.parametrize("stoch", ["deterministic", "empirical"])
def test_ortak_dp_rl_butcesiz_firma_basina_esit(stoch):
    c = _n_firms(_cfg("baseline_daily.yaml", stoch), 2)
    assert substitute_budget(c) is None
    rj = solve_dp_rl_joint(c)
    assert rj.value == pytest.approx(solve_dp_rl_space(c).total, abs=1e-6)
    e = drive_env_joint(rj, c, seed=1)
    assert not e["state_mismatches"]
    assert e["total_cost"] == pytest.approx(simulate_rl_joint(rj, demand_stream(c, 1))["total_cost"], abs=0.05)


@pytest.mark.skipif(not os.environ.get("ISN_SLOW"), reason="~2 dk; ISN_SLOW=1 ile")
def test_ortak_dp_rl_butcesiz_n3_ampirik_esit():
    c = _cfg("baseline_daily.yaml", "empirical")
    assert solve_dp_rl_joint(c).value == pytest.approx(1484.3469, abs=1e-3)
    assert solve_dp_rl_space(c).total == pytest.approx(1484.3469, abs=1e-3)


@pytest.mark.parametrize("stoch", ["deterministic", "empirical"])
def test_ortak_serbest_dp_butcesiz_n1_esit(stoch):
    c = _n_firms(_cfg("baseline_daily.yaml", stoch), 1)
    rj = solve_dp_central_joint(c)
    assert rj.value == pytest.approx(solve_dp_central(c).total, abs=1e-6)
    assert rj.value_iter0 == pytest.approx(rj.value, abs=1e-6)


def test_ortak_dp_rl_hard1_det_pin_ve_ortam(hard1, rl_hard1):
    assert rl_hard1.value == pytest.approx(PINS_HARD1_DET["dp_rl_joint"])
    e = drive_env_joint(rl_hard1, hard1)
    assert not e["state_mismatches"]
    assert e["total_cost"] == pytest.approx(PINS_HARD1_DET["dp_rl_joint"], abs=0.05)
    assert e["substitute_units"] <= 20  # Yirmi varış döneminin her birinde en çok bir birim ikame yapılabilir.
    assert PINS_HARD1_DET["dp_serbest_joint"] <= rl_hard1.value <= PINS_HARD1_DET["B2"]


def test_ortak_serbest_dp_hard1_det_pin_ve_milp_dayatma(hard1):
    r = solve_dp_central_joint(hard1)
    assert r.value == pytest.approx(PINS_HARD1_DET["dp_serbest_joint"])
    assert r.value <= r.value_iter0
    d = demand_stream(hard1, 0)
    sim = simulate_central_joint(r, d)
    assert sim["total_cost"] == pytest.approx(r.value) and sim["budget_used_max"] <= 1
    imp = build_env_oracle(hard1, demand=d, fix_flows=sim["flows"])
    assert imp["status"] == "Optimal"
    assert imp["total_cost"] == pytest.approx(sim["total_cost"], abs=0.05)
    assert build_env_oracle(hard1, disrupt=True, budget=1)["total_cost"] <= r.value + 1e-6


def test_ortak_serbest_dp_butce_gevsedikce_artmaz(hard1):
    vals = [solve_dp_central_joint(hard1, budget=b).value for b in (1, 2, 3)]
    assert vals[0] >= vals[1] >= vals[2]
    assert vals[2] >= 689.4 - 1e-6


def test_kahin_butce_kisiti_ana_hatta_etkisiz():
    c = _cfg("baseline_daily.yaml")
    assert build_env_oracle(c, disrupt=True, budget=None)["total_cost"] == pytest.approx(689.4, abs=0.05)
    assert build_env_oracle(c, disrupt=True, budget=3)["total_cost"] == pytest.approx(689.4, abs=0.05)


def _small_cfg() -> dict:
    """Altı karar günü ve dönem başına bir birim ikame kapasitesi olan iki firmalı bir örnek oluşturur."""
    from isn_ripple.simulation.env import _normalize_keys
    c = _normalize_keys(_n_firms(_cfg("baseline_daily_hard1.yaml"), 2))
    c["simulasyon"]["sim_horizon_days"] = 30
    c["disrupsiyon"]["disrupt_start_day"] = 10
    c["disrupsiyon"]["disrupt_recovery_duration"] = 6
    return c


def test_kaba_kuvvet_el_ornegi_ortak_dp_rl():
    c = _small_cfg()
    r = solve_dp_rl_joint(c)
    spec, ph = r.spec, r.spec.ph
    n, period, cap = r.n_firms, r.period, r.budget
    act_days = [t for t in range(ph.T) if spec.rl_can_act(t)]
    assert len(act_days) == 6 and cap == 1
    d = demand_stream(c, 0)
    order_set = set(ph.order_days)
    best = float("inf")
    for plan in itertools.product((WAIT, SUBSTITUTE), repeat=n * len(act_days)):
        sched = {t: plan[i * n:(i + 1) * n] for i, t in enumerate(act_days)}
        firms = tuple((ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)) for _ in range(n))
        b, total = cap, 0.0
        for t in range(ph.T):
            acts = sched.get(t, tuple([WAIT] * n))
            ext = tuple((m1, p, sup, _apply_action(spec, t, m1, col, a))
                        for (m1, p, sup, col), a in zip(firms, acts))
            qs = tuple(int(d.get((i, t), 0)) if t in order_set else 0 for i in range(n))
            firms, b, cst, _, _ = _joint_day(spec, t, ext, b, qs, period, cap)
            total += cst
        best = min(best, total)
    assert r.value == pytest.approx(best, abs=1e-6)
    e = drive_env_joint(r, c)
    assert not e["state_mismatches"] and e["total_cost"] == pytest.approx(best, abs=0.05)


@pytest.mark.parametrize("stoch", ["deterministic", "empirical"])
def test_ortak_serbest_dp_olay_sirasi_n1_esit(stoch):
    """Tedarik siparişten sonra ulaştığında iki serbest DP yöntemi tek firma için aynı sonucu verir."""
    c = _n_firms(_cfg("baseline_daily.yaml", stoch), 1)
    rj = solve_dp_central_joint(c, varis_siparisten_sonra=True)
    assert rj.value == pytest.approx(solve_dp_central(c, varis_siparisten_sonra=True).total, abs=1e-6)


def test_ortak_serbest_dp_olay_sirasi_hard1_det(hard1):
    """Deterministik çözümün maliyetini ve dönem başına bir birimlik sınırı doğrular."""
    r = solve_dp_central_joint(hard1, varis_siparisten_sonra=True)
    assert r.physics.varis_siparisten_sonra and not solve_dp_central_joint(hard1).physics.varis_siparisten_sonra
    assert r.value == pytest.approx(PINS_HARD1_DET["dp_serbest_joint"])
    sim = simulate_central_joint(r, demand_stream(hard1, 0))
    assert sim["total_cost"] == pytest.approx(r.value) and sim["budget_used_max"] <= 1


def test_ortak_serbest_dp_olay_sirasi_g9_hard1_tutarli():
    """Ampirik talepte ortak DP değerini simülasyon ortalamasıyla karşılaştırır."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    import run_campaign as RC
    spec = RC.load_spec(str(ROOT / "configs" / "campaign" / "g9.yaml"))
    cfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == "hard1"))
    assert solve_dp_central_joint(cfg).value == pytest.approx(1616.9046, abs=1e-3)
    r = solve_dp_central_joint(cfg, varis_siparisten_sonra=True)
    assert r.value == pytest.approx(1582.3538, abs=1e-3)
    assert r.value <= r.value_iter0 + 1e-9
    assert r.value <= 2209.6675
    xs = np.array([simulate_central_joint(r, demand_stream(cfg, s))["total_cost"] for s in range(300)])
    assert abs(xs.mean() - r.value) <= 4 * xs.std(ddof=1) / np.sqrt(len(xs))
