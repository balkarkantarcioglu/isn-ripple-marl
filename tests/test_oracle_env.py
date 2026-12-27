"""Geleceği bilen planlayıcının maliyet ve teslimat hesaplarını simülasyonla karşılaştırır.
Akışlar günlük stok kayıtlarından çıkarılır. Maliyet ise politikanın karar aralığına göre hesaplanır.
"""

from __future__ import annotations

import copy
import pathlib

import pytest
import yaml

pulp = pytest.importorskip("pulp")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

from isn_ripple.baselines.b3_oracle_env import (  # noqa: E402
    SCENARIOS,
    build_env_oracle,
    demand_stream,
    solve_env_scenarios,
)
from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _cfg(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


ENV_PINS = {
    "baseline_daily.yaml": {"B0": 2634.0, "B1": 2360.4, "B2": 2364.0},
    "baseline.yaml": {"B0": 2742.0, "B1": 2528.4, "B2": 2404.8},
}
ORACLE_PINS = {
    "baseline_daily.yaml": {"bozulmasiz_serbest": 612.0, "bozulmali_serbest_min": 689.4,
                            "bozulmali_serbest_tamservis": 689.4,
                            "bozulmali_kisitli_tamservis": 689.4},
    "baseline.yaml": {"bozulmasiz_serbest": 612.0, "bozulmali_serbest_min": 684.0,
                      "bozulmali_serbest_tamservis": 684.0,
                      "bozulmali_kisitli_tamservis": 689.4},
}
POLICIES = {"B0": (0, True), "B2": (3, True), "B1": (0, False)}


def rollout_trace(cfg, action, collab_manual=True, step_days=None, seed=0, disrupt=True):
    """Politikayı çalıştırıp maliyeti, stok yörüngesini ve akış olaylarını döndürür."""
    env = IsnParallelEnv(cfg, info_sharing="local", seed=seed, collab_manual=collab_manual,
                         step_days=step_days, disrupt_active=disrupt)
    env.reset(seed=seed)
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
    inv, cost, done, info = {}, 0.0, False, {}
    while not done:
        _, rew, _, _, info = env.step({a: action for a in env.agents})
        cost += -next(iter(rew.values()))
        inv[env.t - 1] = [(f.m1_inventory, f.p_inventory) for f in env.network.factories]
        done = not env.agents
    return dict(cost=round(cost, 1), inv=inv, lost=lost, orders=orders, subs=subs,
                shares=shares, df=next(iter(info.values()))["demand_fulfillment"],
                summary=env.metrics.summary())


def flows_from_trace(tr, cfg):
    """Günlük stok kayıtlarından tedarik, üretim ve sevkiyat miktarlarını çıkarır."""
    T = cfg["simülasyon"]["sim_horizon_days"]
    init = cfg["envanter"]["initial_stock"]
    n = cfg["topoloji"]["n_firms"]
    lost_units = {}
    for f, d, u in tr["lost"]:
        lost_units[(f, d)] = lost_units.get((f, d), 0) + u
    ship = {k: q - lost_units.get(k, 0) for k, q in tr["orders"].items()}
    sup, prod = {}, {}
    for i in range(n):
        pm, pp = init, init
        for t in range(T):
            m1, p = tr["inv"][t][i]
            pr = p - pp + ship.get((i, t), 0)
            su_in = tr["subs"].get((i, t), 0)
            sh_in = sum(v for (k, j, a), v in tr["shares"].items() if j == i and a == t)
            sh_out = sum(v for (k, j, a), v in tr["shares"].items() if k == i and a == t)
            prod[(i, t)] = pr
            sup[(i, t)] = m1 - pm + pr - su_in - sh_in + sh_out
            pm, pp = m1, p
    return dict(sup=sup, prod=prod, ship=ship, su=tr["subs"], sh=tr["shares"])


def assert_trajectory_reproduced(cfg, action, manual, seed=0):
    """Ortamın yörüngesini planlayıcıya vererek maliyet ve teslimat sonuçlarını karşılaştırır."""
    tr_cost = rollout_trace(cfg, action, manual, seed=seed)
    tr = rollout_trace(cfg, action, manual, step_days=1, seed=seed)  # Akışları çıkarmak için stoklar her gün kaydedilir.
    fl = flows_from_trace(tr, cfg)
    assert all(v >= 0 for v in list(fl["sup"].values()) + list(fl["prod"].values()))
    r = build_env_oracle(cfg, demand=tr["orders"], disrupt=True, fix_flows=fl)
    assert r["status"] == "Optimal"
    assert r["total_cost"] == pytest.approx(tr_cost["cost"], abs=0.05)
    assert r["df"] == tr_cost["df"]
    return r, tr_cost


@pytest.mark.parametrize("policy", ["B0", "B1", "B2"])
def test_gunluk_hat_yorunge_dayatma_birebir(policy):
    """Günlük kararlarda üç referans politikanın maliyetlerini doğrular."""
    cfg = _cfg("baseline_daily.yaml")
    act, manual = POLICIES[policy]
    r, tr = assert_trajectory_reproduced(cfg, act, manual)
    assert tr["cost"] == pytest.approx(ENV_PINS["baseline_daily.yaml"][policy], abs=0.05)


@pytest.mark.parametrize("policy", ["B0", "B1"])
def test_eski_hat_yorunge_dayatma_birebir(policy):
    """Koşulsuz ikamenin yörüngesi karar sıklığına bağlı olduğundan üç günlük karşılaştırma B0 ve B1 ile sınırlıdır."""
    cfg = _cfg("baseline.yaml")
    act, manual = POLICIES[policy]
    r, tr = assert_trajectory_reproduced(cfg, act, manual)
    assert tr["cost"] == pytest.approx(ENV_PINS["baseline.yaml"][policy], abs=0.05)


@pytest.mark.parametrize("scen,rule,seed", [("empirical", "all_or_nothing", 0),
                                            ("empirical", "partial", 1),
                                            ("demand_only", "all_or_nothing", 7),
                                            ("demand_only", "partial", 0)])
def test_stokastik_yorunge_dayatma_iki_kural(scen, rule, seed):
    """İki talep dağılımında ve iki karşılama kuralında ortam ile planlayıcıyı karşılaştırır."""
    cfg = copy.deepcopy(_cfg("baseline_daily.yaml"))
    cfg["stochasticity"] = scen
    cfg["karsilama"] = {"mode": rule}
    for policy in ("B0", "B2"):
        act, manual = POLICIES[policy]
        assert_trajectory_reproduced(cfg, act, manual, seed=seed)


@pytest.mark.parametrize("scen", ["empirical", "demand_only"])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_talep_akisi_ortamla_ayni(scen, seed):
    """Aynı tohumla üretilen siparişlerin ortamın siparişleriyle eşleştiğini doğrular."""
    cfg = copy.deepcopy(_cfg("baseline_daily.yaml"))
    cfg["stochasticity"] = scen
    ds = {k: v for k, v in demand_stream(cfg, seed).items() if v > 0}
    for policy in ("B0", "B1"):
        act, manual = POLICIES[policy]
        tr = rollout_trace(cfg, act, manual, seed=seed)
        assert tr["orders"] == ds
    if scen == "empirical":
        assert set(ds.values()) <= {1, 2, 3} and len(ds) == 3 * 39


def test_full_modda_kahin_tanimsiz():
    cfg = copy.deepcopy(_cfg("baseline_daily.yaml"))
    cfg["stochasticity"] = "full"
    with pytest.raises(ValueError, match="full"):
        demand_stream(cfg, 0)


@pytest.fixture(scope="module")
def daily_results():
    return {r["key"]: r for r in solve_env_scenarios(_cfg("baseline_daily.yaml"))}


@pytest.fixture(scope="module")
def old_results():
    return {r["key"]: r for r in solve_env_scenarios(_cfg("baseline.yaml"))}


@pytest.mark.parametrize("key", [k for k, _, _ in SCENARIOS])
def test_pin_gunluk_hat(daily_results, key):
    r = daily_results[key]
    assert r["status"] == "Optimal"
    assert r["total_cost"] == pytest.approx(ORACLE_PINS["baseline_daily.yaml"][key], abs=0.1)


@pytest.mark.parametrize("key", [k for k, _, _ in SCENARIOS])
def test_pin_eski_hat(old_results, key):
    r = old_results[key]
    assert r["status"] == "Optimal"
    assert r["total_cost"] == pytest.approx(ORACLE_PINS["baseline.yaml"][key], abs=0.1)


def test_siralama_ve_ayristirma(daily_results, old_results):
    for res in (daily_results, old_results):
        a = res["bozulmasiz_serbest"]["total_cost"]
        b = res["bozulmali_serbest_min"]["total_cost"]
        c = res["bozulmali_serbest_tamservis"]["total_cost"]
        d = res["bozulmali_kisitli_tamservis"]["total_cost"]
        assert a <= b <= c <= d
        for r in res.values():
            parts = r["holding_cost"] + r["lost_cost"] + r["sub_cost"] + r["viability_cost"]
            assert r["total_cost"] == pytest.approx(parts, abs=0.3)
            assert r["rule"] == "all_or_nothing" and r["lambda"] == 8.0
        for key in ("bozulmasiz_serbest", "bozulmali_serbest_tamservis",
                    "bozulmali_kisitli_tamservis"):
            assert res[key]["df"] == 114 and res[key]["lost_orders"] == 0


def test_oracle_her_politikanin_altinda(daily_results, old_results):
    """Planlayıcının maliyeti aynı karar aralığında referans politikaların maliyetlerini aşmaz."""
    for name, res in (("baseline_daily.yaml", daily_results), ("baseline.yaml", old_results)):
        bound = res["bozulmali_serbest_min"]["total_cost"]
        assert bound < min(ENV_PINS[name].values())


def test_lambda_sifirda_eski_referans_324():
    """Yaşayabilirlik ağırlığı sıfırken kesintisiz senaryonun maliyetini doğrular."""
    cfg = _cfg("baseline_daily.yaml")
    r0 = build_env_oracle(cfg, disrupt=False, viability_weight=0.0)
    r8 = build_env_oracle(cfg, disrupt=False, viability_weight=8.0)
    assert r0["total_cost"] == pytest.approx(324.0, abs=0.1)
    assert r8["total_cost"] == pytest.approx(612.0, abs=0.1)
    assert r8["starved_firm_days"] == 0 and r8["viability_cost"] == 0.0
    assert r0["holding_cost"] == pytest.approx(324.0, abs=0.1)


def test_deterministikte_iki_kural_ozdes():
    """Birimlik siparişlerde kısmi karşılama maliyet sınırlarını değiştirmez."""
    a = {r["key"]: r["total_cost"] for r in solve_env_scenarios(_cfg("baseline_daily.yaml"))}
    b = {r["key"]: r["total_cost"] for r in solve_env_scenarios(_cfg("baseline_daily_partial.yaml"))}
    assert a == b


def test_isbirliksiz_referans_bozulmali_kayip_uretir():
    """Kesinti sırasında iş birliği yasağının maliyet sınırına etkisini sınar."""
    cfg = _cfg("baseline_daily.yaml")
    r = build_env_oracle(cfg, disrupt=True, no_collab=True)
    rc = build_env_oracle(cfg, disrupt=True, no_collab=False)
    assert r["status"] == "Optimal" and r["substitute_units"] == 0 and r["share_units"] == 0
    assert r["total_cost"] > rc["total_cost"]


def test_env_info_df_kismi_teslimi_saymaz():
    """Kısmen teslim edilen siparişlerin tam teslim sayılmadığını doğrular."""
    cfg = copy.deepcopy(_cfg("baseline_daily.yaml"))
    cfg["stochasticity"] = "empirical"
    cfg["karsilama"] = {"mode": "partial"}
    tr = rollout_trace(cfg, 3, True, seed=0)
    assert tr["summary"]["partial_orders"] > 0
    assert tr["df"] == tr["summary"]["demand_fulfillment"]
