"""Talep miktarının dağılımını ve rastgele sonuçların aynı tohumla tekrarlanabildiğini sınar.
Talep miktarının dağılımı, teslim süresi ve kesinti başlangıcındaki rastgelelikten bağımsız seçilebilir.
"""

from __future__ import annotations

import copy
import pathlib

import numpy as np
import pytest
import yaml

from isn_ripple.simulation.env import IsnSimulation
from isn_ripple.config_schema import IsnConfig
from isn_ripple.simulation.stochasticity import (
    DEFAULT_DEMAND_PMF,
    build_stoch_model,
    parse_demand_pmf,
)

CFG_PATH = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"


@pytest.fixture
def base_config():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def _cfg(base, mode):
    c = copy.deepcopy(base)
    c["stochasticity"] = mode
    return c


def _run(config, seed):
    """Kesinti sırasında iş birliği olmadan karşılanan sipariş sayısını döndürür."""
    return IsnSimulation(config, seed=seed, disrupt_active=True,
                         collaboration_active=False).run()["demand_fulfillment"]


@pytest.mark.parametrize("mode", ["demand_only", "empirical", "full"])
def test_same_seed_same_result(base_config, mode):
    """Aynı tohum aynı sonucu verir."""
    cfg = _cfg(base_config, mode)
    a = _run(cfg, seed=123)
    b = _run(cfg, seed=123)
    assert a == b, f"[{mode}] aynı tohumla farklı sonuçlar alındı: {a} != {b}"


@pytest.mark.parametrize("mode", ["demand_only", "empirical", "full"])
def test_different_seed_different_result(base_config, mode):
    """Denemelerde en az iki tohum farklı sonuç verir."""
    cfg = _cfg(base_config, mode)
    results = [_run(cfg, seed=s) for s in range(6)]
    assert len(set(results)) > 1, f"[{mode}] tüm tohumlar aynı sonucu verdi: {results}"


@pytest.mark.parametrize("mode", ["demand_only", "empirical", "full"])
def test_variance_nonzero_over_10_seeds(base_config, mode):
    """On tohumda karşılanan sipariş sayısının varyansı sıfırdan büyüktür."""
    cfg = _cfg(base_config, mode)
    results = np.array([_run(cfg, seed=s) for s in range(10)], dtype=float)
    print(f"\n[{mode}] 10 tohum için zamanında karşılanan sipariş sayıları (DF) {results.tolist()}  standart sapma={results.std():.3f}")
    assert results.std() > 0.0, f"[{mode}] 10 tohumda varyans sıfır: {results.tolist()}"


def test_deterministic_ignores_seed(base_config):
    """Deterministik sonuçlar tohumdan bağımsızdır."""
    cfg = _cfg(base_config, "deterministic")
    assert _run(cfg, seed=1) == _run(cfg, seed=999)


def test_invalid_mode_raises(base_config):
    """Tanımsız rastgelelik seçeneği reddedilir."""
    cfg = _cfg(base_config, "invalid")
    with pytest.raises(ValueError, match="stochasticity"):
        IsnSimulation(cfg, seed=0).run()


def test_full_without_seed_raises(base_config):
    """`full` seçeneği tohum gerektirir."""
    cfg = _cfg(base_config, "full")
    with pytest.raises(ValueError, match="seed"):
        IsnSimulation(cfg, seed=None)


def test_build_stoch_model_deterministic_has_no_rng(base_config):
    """Deterministik model rastgele sayı üreteci oluşturmaz."""
    cfg = _cfg(base_config, "deterministic")
    model = build_stoch_model(cfg, seed=None)
    assert model.rng is None
    assert model.order_quantity(1) == 1
    assert model.lead_time(4) == 4
    assert model.disrupt_start(58) == 58


def test_parallel_env_seed_chain():
    """Paralel ortamda talep sonuçlarının tohuma bağlılığını sınar."""
    pytest.importorskip("pettingzoo")
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    cfg["stochasticity"] = "demand_only"

    def rollout(seed):
        env = IsnParallelEnv(cfg, seed=seed)
        obs, _ = env.reset(seed=seed)
        done, info = False, {}
        while not done:
            obs, rew, terms, truncs, info = env.step({a: 0 for a in env.agents})
            done = (not env.agents) or all(terms.values())
        return next(iter(info.values()))["demand_fulfillment"]

    assert rollout(5) == rollout(5)
    assert len({rollout(s) for s in range(6)}) > 1


def test_parallel_env_full_requires_seed():
    """Paralel ortam `full` seçeneğinde tohumsuz başlatılamaz."""
    pytest.importorskip("pettingzoo")
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    cfg["stochasticity"] = "full"
    env = IsnParallelEnv(cfg, seed=None)
    with pytest.raises(ValueError, match="seed"):
        env.reset(seed=None)


def _empirical_cfg(base, **stok):
    cfg = copy.deepcopy(base)
    cfg["stochasticity"] = "empirical"
    cfg.setdefault("stokastisite", {}).update(stok)
    return cfg


def test_empirical_shortcut_normalizes_to_demand_only(base_config):
    """`empirical` seçeneğinde yalnızca talep rastgeledir ve miktar ampirik dağılımdan çekilir."""
    m = build_stoch_model(_empirical_cfg(base_config), seed=0)
    assert m.mode == "demand_only"
    assert m.demand_dist == "empirical"
    assert m.scenario == "empirical"


def test_empirical_support_is_respected(base_config):
    """Üretilen miktarlar dağılımda tanımlı değerlerle sınırlıdır."""
    m = build_stoch_model(_empirical_cfg(base_config), seed=7)
    draws = {m.order_quantity(1) for _ in range(20_000)}
    assert draws == set(DEFAULT_DEMAND_PMF), f"Dağılımın desteği dışında talep gerçekleşmesi: {draws}"


def test_empirical_frequencies_match_pmf(base_config):
    """Örneklemdeki göreli sıklıkları tanımlı olasılıklarla karşılaştırır."""
    m = build_stoch_model(_empirical_cfg(base_config), seed=11)
    draws = np.array([m.order_quantity(1) for _ in range(200_000)])
    for value, prob in DEFAULT_DEMAND_PMF.items():
        observed = float((draws == value).mean())
        assert abs(observed - prob) < 0.01, f"{value}: gözlenen oran {observed:.4f}, beklenen olasılık {prob}"
    assert abs(draws.mean() - 1.4) < 0.01
    assert abs(m.expected_order_size - 1.4) < 1e-9


def test_empirical_max_below_target_inventory(base_config):
    """En büyük ampirik sipariş hedef stok düzeyinin altındadır."""
    m = build_stoch_model(_empirical_cfg(base_config), seed=0)
    assert int(m.pmf_values.max()) < base_config["envanter"]["target_inventory_S"]


def test_empirical_and_poisson_are_different_scenarios(base_config):
    """Aynı tohumla Poisson ve ampirik dağılımlardan farklı miktarlar elde edilir."""
    poisson = _cfg(base_config, "demand_only")
    assert _run(poisson, seed=3) != _run(_empirical_cfg(base_config), seed=3)


def test_axes_are_independent_full_plus_empirical(base_config):
    """`full` seçeneğinde talep miktarı ampirik dağılımdan çekilebilir."""
    cfg = copy.deepcopy(base_config)
    cfg["stochasticity"] = "full"
    cfg.setdefault("stokastisite", {})["demand_quantity_dist"] = "empirical"
    m = build_stoch_model(cfg, seed=5)
    assert m.mode == "full" and m.demand_dist == "empirical"
    assert {m.order_quantity(1) for _ in range(5_000)} == set(DEFAULT_DEMAND_PMF)
    assert m.lead_time(4) != 4
    assert m.disrupt_start(58) != 58


def test_custom_pmf_is_used_not_the_default(base_config):
    """Yapılandırmada belirtilen dağılım varsayılanın yerini alır."""
    m = build_stoch_model(_empirical_cfg(base_config, demand_pmf={2: 0.5, 5: 0.5}), seed=1)
    assert {m.order_quantity(1) for _ in range(2_000)} == {2, 5}
    assert abs(m.expected_order_size - 3.5) < 1e-9


@pytest.mark.parametrize("bad_pmf, pattern", [
    ({1: 0.5, 2: 0.2}, "toplamı 1 olmalı"),
    ({1: 1.5, 2: -0.5}, "negatif"),
    ({}, "demand_pmf"),
    ({1.5: 1.0}, "tam sayı"),
    ({-1: 1.0}, "negatif"),
])
def test_invalid_pmf_rejected(base_config, bad_pmf, pattern):
    """Geçersiz olasılık dağılımı simülasyon başlamadan reddedilir."""
    with pytest.raises(ValueError, match=pattern):
        build_stoch_model(_empirical_cfg(base_config, demand_pmf=bad_pmf), seed=0)


def test_parse_demand_pmf_sorts_and_normalizes_keys():
    """Metin biçimindeki miktarlar tam sayıya çevrilip sıralanır."""
    values, probs = parse_demand_pmf({"3": 0.1, "1": 0.7, "2": 0.2})
    assert values.tolist() == [1, 2, 3]
    assert np.allclose(probs, [0.7, 0.2, 0.1])


def test_invalid_demand_quantity_dist_rejected(base_config):
    """Tanımsız talep miktarı dağılımı reddedilir."""
    cfg = _cfg(base_config, "demand_only")
    cfg.setdefault("stokastisite", {})["demand_quantity_dist"] = "lognormal"
    with pytest.raises(ValueError, match="demand_quantity_dist"):
        build_stoch_model(cfg, seed=0)


def test_deterministic_unaffected_by_pmf_block(base_config):
    """Ampirik olasılıkların dosyada bulunması deterministik sonucu değiştirmez."""
    cfg = _cfg(base_config, "deterministic")
    cfg.setdefault("stokastisite", {})["demand_quantity_dist"] = "empirical"
    m = build_stoch_model(cfg, seed=None)
    assert m.rng is None and m.demand_dist == "poisson"
    assert m.order_quantity(1) == 1
    from isn_ripple.simulation.env import IsnSimulation
    assert IsnSimulation(cfg, seed=None, disrupt_active=False,
                         collaboration_active=False).run()["demand_fulfillment"] == 114
    assert IsnSimulation(cfg, seed=None, disrupt_active=True,
                         collaboration_active=False).run()["demand_fulfillment"] == 78


def test_schema_binds_empirical_shortcut(base_config):
    """Yapılandırma şeması `empirical` seçildiğinde miktar dağılımını da belirler."""
    cfg = copy.deepcopy(base_config)
    cfg["stochasticity"] = "empirical"
    validated = IsnConfig.model_validate(cfg)
    assert validated.stokastisite.demand_quantity_dist == "empirical"
    assert validated.stokastisite.demand_pmf == DEFAULT_DEMAND_PMF


def test_schema_rejects_bad_pmf(base_config):
    """Şema geçersiz olasılıkları reddeder."""
    cfg = copy.deepcopy(base_config)
    cfg["stochasticity"] = "empirical"
    cfg.setdefault("stokastisite", {})["demand_pmf"] = {1: 0.6, 2: 0.2}
    with pytest.raises(Exception, match="toplamı 1 olmalı"):
        IsnConfig.model_validate(cfg)


def test_baseline_yaml_talep_olasiliklari():
    """Replikasyon dosyasındaki ampirik talep olasılıklarını doğrular."""
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stokastisite"]["demand_pmf"] == DEFAULT_DEMAND_PMF
    assert cfg["stokastisite"]["demand_quantity_dist"] == "poisson"
