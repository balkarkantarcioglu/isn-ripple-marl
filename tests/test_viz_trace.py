"""Görselleştirme için kaydedilen stok, maliyet ve transfer verilerini simülasyon sonuçlarıyla karşılaştırır."""

from __future__ import annotations

import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cfg():
    return CONFIG


@pytest.mark.parametrize("policy, exp_df, exp_cost", [
    ("b0_noop", 78, 2742.0),
    ("b2_ikame", 114, 2404.8),
])
def test_trace_matches_published_env_accounting(cfg, policy, exp_df, exp_cost):
    """Kayıtlardaki teslimat sayısını ve maliyeti referans değerlerle karşılaştırır."""
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy=policy, seed=0)
    assert tr.demand_fulfillment == exp_df
    assert tr.total_cost == pytest.approx(exp_cost, abs=0.05)


def test_trace_equals_direct_env_rollout(cfg):
    """Günlük kayıt tutmak simülasyon sonucunu değiştirmez."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    from isn_ripple.viz.trace import record_trace

    env = IsnParallelEnv(cfg, info_sharing="local", seed=3)
    obs, _ = env.reset(seed=3)
    team_r, done, info = 0.0, False, {}
    while not done:
        obs, rew, terms, _, info = env.step({a: 3 for a in env.agents})
        team_r += next(iter(rew.values()))
        done = (not env.agents) or all(terms.values())
    ref_cost, ref_df = -team_r, next(iter(info.values()))["demand_fulfillment"]

    tr = record_trace(cfg, policy="b2_ikame", seed=3)
    assert tr.demand_fulfillment == ref_df
    assert tr.total_cost == pytest.approx(ref_cost, abs=1e-6)


def test_no_disruption_upper_bound(cfg):
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy="b0_noop", seed=0, disrupt_active=False)
    assert tr.demand_fulfillment == 114
    assert tr.total_lost == 0
    assert not tr.disrupted.any()


def test_b1_auto_hierarchy_recovers_ripple(cfg):
    """Otomatik iş birliğinde B1 ile karşılanan sipariş sayısını doğrular."""
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy="b1_kural", seed=0)
    assert tr.demand_fulfillment == 114
    assert tr.total_cost == pytest.approx(2528.4, abs=0.05)
    assert tr.meta["share_events"] > 0
    assert len(tr.transfers) > 0


def test_telemetry_hook_is_side_effect_free(cfg):
    """Transferleri kaydetmek simülasyon sonucunu değiştirmez."""
    from isn_ripple.simulation.env import IsnSimulation
    from isn_ripple.viz.trace import record_trace

    plain = IsnSimulation(cfg, seed=42, disrupt_active=True,
                          collaboration_active=True, tta=0).run()
    traced = record_trace(cfg, policy="b1_kural", seed=42)
    assert traced.demand_fulfillment == plain["demand_fulfillment"]
    assert traced.total_lost == plain["lost_sales"]


def test_transfer_events_are_conserved(cfg):
    """Transfer kayıtlarıyla denetleyicinin sayaçlarını karşılaştırır."""
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy="b2_ikame", seed=0)
    total_sub = sum(e["substitute_qty"] for e in tr.transfers)
    assert total_sub == pytest.approx(tr.substitute_units)
    assert all(0 <= e["to"] < tr.n_firms for e in tr.transfers)


def test_lost_event_count_matches_cumulative(cfg):
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy="b0_noop", seed=0)
    assert len(tr.lost_events) == tr.total_lost


def test_trace_array_shapes(cfg):
    from isn_ripple.viz.trace import record_trace
    tr = record_trace(cfg, policy="b2_ikame", seed=0, step_days=3)
    T, n = tr.horizon, tr.n_firms
    assert tr.m1.shape == (T, n) and tr.p.shape == (T, n)
    assert tr.days.shape == (T,) and tr.disrupted.shape == (T,)
    K = len(tr.decision_days)
    assert K == -(-T // 3)
    assert tr.actions.shape == (K, n)
    assert tr.step_cost.shape == (K,)
    assert tr.obs.shape == (K, n, tr.meta["obs_dim"])
    assert ((tr.stress >= 0) & (tr.stress <= 1)).all()


def test_hardening_budget_couples_firms(cfg):
    """Sınırlı ikame kapasitesinde koşulsuz ikamenin teslimat kaybını tamamen önleyemediğini doğrular."""
    import copy

    from isn_ripple.viz.trace import record_trace
    hard = copy.deepcopy(cfg)
    hard.setdefault("üretim", {})["substitute_capacity_per_period"] = 1
    tr = record_trace(hard, policy="b2_ikame", seed=0)
    assert tr.demand_fulfillment < 114
    assert tr.sub_remaining.min() == 0.0


def test_shared_info_widens_observation(cfg):
    from isn_ripple.viz.trace import record_trace
    loc = record_trace(cfg, policy="b0_noop", seed=0, info_sharing="local")
    shr = record_trace(cfg, policy="b0_noop", seed=0, info_sharing="shared")
    assert shr.meta["obs_dim"] == loc.meta["obs_dim"] + (loc.n_firms - 1)
    assert shr.demand_fulfillment == loc.demand_fulfillment


def test_unknown_policy_raises(cfg):
    from isn_ripple.viz.trace import record_trace
    with pytest.raises(ValueError, match="Bilinmeyen politika"):
        record_trace(cfg, policy="yok_boyle_bir_sey")


def test_dataframe_export(cfg):
    pytest.importorskip("pandas")
    from isn_ripple.viz.trace import record_trace, summary_table
    tr = record_trace(cfg, policy="b1_kural", seed=0)
    df = tr.to_dataframe()
    assert len(df) == tr.horizon * tr.n_firms
    assert {"gun", "firma", "M1", "P", "gerilim"} <= set(df.columns)
    assert len(summary_table([tr, tr])) == 2
