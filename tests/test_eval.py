"""Politika karşılaştırmalarında kullanılan istatistikleri, yaşayabilirlik ölçülerini ve maliyetleri sınar."""

from __future__ import annotations

import numpy as np
import pytest

from isn_ripple.eval import (
    bootstrap_ci,
    cohens_d,
    compare,
    holm_bonferroni,
    paired_diff_bootstrap_ci,
)


def test_bootstrap_ci_covers_true_mean():
    """Güven aralığının bilinen ortalamayı kapsadığını doğrular."""
    rng = np.random.default_rng(123)
    x = rng.normal(loc=10.0, scale=2.0, size=200)
    ci = bootstrap_ci(x, n_boot=5000, seed=0)
    assert ci.low < ci.point < ci.high
    assert abs(ci.point - x.mean()) < 1e-9
    assert ci.low < 10.0 < ci.high


def test_bootstrap_ci_deterministic():
    """Aynı tohumla hesaplanan güven aralıkları eşleşir."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a = bootstrap_ci(x, n_boot=2000, seed=42)
    b = bootstrap_ci(x, n_boot=2000, seed=42)
    assert (a.low, a.point, a.high) == (b.low, b.point, b.high)


def test_paired_diff_ci_excludes_zero_for_clear_shift():
    """İkinci örnekleme sabit bir değer eklenince farkın güven aralığı sıfırın altında kalır."""
    rng = np.random.default_rng(7)
    a = rng.normal(0, 1, size=50)
    b = a + 3.0
    ci = paired_diff_bootstrap_ci(a, b, n_boot=5000, seed=0)
    assert ci.high < 0.0
    assert not (ci.low <= 0.0 <= ci.high)


def test_cohens_d_sign_and_magnitude():
    """Örneklemlerin sırası değişince etki büyüklüğünün işareti değişir."""
    a = np.array([5.0, 6.0, 5.5, 6.2, 5.8])
    b = np.array([1.0, 1.2, 0.9, 1.1, 1.0])
    d = cohens_d(a, b, paired=True)
    assert d > 0.8
    assert cohens_d(b, a, paired=True) == pytest.approx(-d)


def test_cohens_d_zero_variance_zero_diff():
    """Eşleştirilmiş farkların tümü sıfırsa etki büyüklüğü de sıfırdır."""
    x = np.array([2.0, 2.0, 2.0])
    assert cohens_d(x, x, paired=True) == 0.0


def test_cohens_d_independent_runs():
    a = np.array([5.0, 6.0, 5.5, 6.2, 5.8, 5.1])
    b = np.array([1.0, 1.2, 0.9, 1.1, 1.0, 1.3])
    d = cohens_d(a, b, paired=False, hedges=True)
    assert d > 1.0


def test_holm_monotone_and_bounds():
    """Holm düzeltmesinden sonra her p değeri ilk değeri ile 1 arasında kalır."""
    p = np.array([0.01, 0.04, 0.03, 0.005])
    res = holm_bonferroni(p, alpha=0.05)
    adj = res["adjusted"]
    assert adj.shape == p.shape
    assert np.all(adj >= p - 1e-12)
    assert np.all(adj <= 1.0)


def test_holm_matches_manual_smallest():
    """Bu örnekte en küçük p değeri karşılaştırma sayısıyla çarpılır."""
    p = np.array([0.001, 0.5, 0.5, 0.5])
    res = holm_bonferroni(p, alpha=0.05)
    assert res["adjusted"][0] == pytest.approx(0.004)
    assert res["reject"][0]


def test_holm_empty():
    res = holm_bonferroni([], alpha=0.05)
    assert res["adjusted"].size == 0 and res["reject"].size == 0


def test_compare_better_direction():
    """Ortalama maliyeti düşük olan politika tercih edilir."""
    a = np.array([100.0, 102.0, 98.0, 101.0])
    b = np.array([150.0, 152.0, 148.0, 151.0])
    c = compare(a, b, higher_is_better=False, name_a="iyi", name_b="kötü")
    assert c.better == "iyi"
    assert c.mean_a < c.mean_b


def test_compare_wilcoxon_small_p_for_consistent_shift():
    """Tutarlı bir fark için Wilcoxon testinin p değerini sınar."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, size=20)
    b = a + 2.0
    c = compare(a, b, higher_is_better=True, n_boot=2000)
    assert c.wilcoxon_p < 0.01


def test_crn_run_paired_smoke():
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.eval.crn_runner import BUILTIN_POLICIES, run_paired, select_metric

    cfg_path = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seeds = [0, 1]
    results = run_paired(config, BUILTIN_POLICIES, seeds)

    for name in BUILTIN_POLICIES:
        assert set(results[name].keys()) == {"cost", "df"}
        assert results[name]["cost"].shape == (len(seeds),)
        assert np.all(np.isfinite(results[name]["cost"]))

    df = select_metric(results, "df")
    assert df["B2_greedy_substitute"].mean() >= df["B0_noop"].mean()


def test_tau_k_from_series_pure():
    """Eşiğin altına ilk düşen düğümü ve düşüş zamanını doğrular."""
    from isn_ripple.eval.time_to_exit_viability import tau_k_from_series

    times = [0.0, 3.0, 6.0, 9.0]
    inv = {"F0": [4, 3, 0, 0], "F1": [4, 4, 2, 1], "F2": [4, 4, 4, 4]}
    r = tau_k_from_series(times, inv, threshold=1.0, t_max=9.0)
    assert r["tau_k"] == 6.0
    assert r["first_node"] == "F0"
    assert r["censored"] is False
    assert r["per_node"] == {"F0": 6.0, "F1": None, "F2": None}


def test_tau_k_from_series_censored():
    """Hiçbir düğüm eşiğin altına düşmezse ilk çıkış zamanı ufuk sonunda sansürlenir."""
    from isn_ripple.eval.time_to_exit_viability import tau_k_from_series

    times = [0.0, 3.0, 6.0]
    inv = {"F0": [4, 3, 2], "F1": [4, 4, 4]}
    r = tau_k_from_series(times, inv, threshold=1.0, t_max=6.0)
    assert r["tau_k"] == 6.0
    assert r["censored"] is True
    assert r["first_node"] is None


def test_tau_k_reference_policies_smoke():
    """Koşulsuz ikamede ortanca çıkış zamanı müdahalesiz duruma göre daha erken olmaz."""
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.eval.time_to_exit_viability import (
        aggregate_policy,
        reference_policies,
        tau_k_over_seeds,
    )

    cfg_path = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    config["stochasticity"] = "demand_only"
    seeds = [0, 1, 2, 3]
    refs = reference_policies()
    agg = {n: aggregate_policy(tau_k_over_seeds(config, fn, seeds, threshold=1.0))
           for n, fn in refs.items()}
    assert agg["B2_greedy_substitute"]["median"] >= agg["B0_noop"]["median"]
    for a in agg.values():
        assert a["ci_low"] <= a["median"] <= a["ci_high"]
        assert 0.0 <= a["censor_rate"] <= 1.0


def test_b1_cost_rollout_anchor():
    """Maliyet hesabının B1 ile karşılanan sipariş sayısını değiştirmediğini doğrular."""
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.eval.b1_cost import rollout_b1
    from isn_ripple.simulation.env import IsnSimulation

    cfg_path = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    for tta in (0, 28):
        r = rollout_b1(config, seed=0, tta=tta)
        ref = IsnSimulation(config, seed=0, disrupt_active=True,
                            collaboration_active=True, tta=tta).run()
        assert r["df"] == ref["demand_fulfillment"], f"Uyum süresi {tta} gün olduğunda DF kayıtlı değerle uyuşmadı."
        assert r["cost"] > 0
    assert rollout_b1(config, seed=0, tta=0)["df"] == 114


def test_isnparallelenv_collab_manual_default_unchanged():
    """Ortamın varsayılan ayarında iş birliği kararını ajan verir."""
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    cfg_path = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    env = IsnParallelEnv(config, seed=0)
    assert env.collab_manual is True
    assert env.tta == 0
    env.reset(seed=0)
    assert env.network.collaboration.manual is True


def test_viability_penalty_reconstruction():
    """İki ağırlık arasındaki maliyet farkını stok kayıtlarından hesaplanan yaşayabilirlik cezasıyla karşılaştırır."""
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.eval.time_to_exit_viability import reference_policies, simulate_trajectory

    root = pathlib.Path(__file__).parent.parent
    c8 = yaml.safe_load((root / "configs" / "baseline.yaml").read_text(encoding="utf-8"))
    c0 = yaml.safe_load((root / "configs" / "baseline_lambda0.yaml").read_text(encoding="utf-8"))
    assert c8["odul"]["viability_weight"] == 8.0
    assert c0["odul"]["viability_weight"] == 0.0
    lam, step = 8.0, 3.0

    def penalty(traj):
        nodes = list(traj["inv"])
        return sum(sum(1 for nd in nodes if traj["inv"][nd][i] == 0) * lam * step
                   for i in range(1, len(traj["times"])))

    fn = reference_policies()["B2_greedy_substitute"]
    for mode in ("demand_only", "full"):
        for seed in (0, 1):
            t8 = simulate_trajectory({**c8, "stochasticity": mode}, fn, seed)
            t0 = simulate_trajectory({**c0, "stochasticity": mode}, fn, seed)
            assert t8["df"] == t0["df"]
            assert abs((t8["cost"] - t0["cost"]) - penalty(t8)) < 1e-6


def test_deterministic_114_78_anchor_scenario():
    """Kesinti sırasında B0 ve B2 ile karşılanan sipariş sayılarını doğrular."""
    pytest.importorskip("pettingzoo")
    import pathlib

    import yaml

    from isn_ripple.eval.time_to_exit_viability import reference_policies, simulate_trajectory

    root = pathlib.Path(__file__).parent.parent
    cfg = yaml.safe_load((root / "configs" / "baseline.yaml").read_text(encoding="utf-8"))
    cfg["stochasticity"] = "deterministic"
    pol = reference_policies()
    assert simulate_trajectory(cfg, pol["B0_noop"], 0)["df"] == 78
    assert simulate_trajectory(cfg, pol["B2_greedy_substitute"], 0)["df"] == 114
