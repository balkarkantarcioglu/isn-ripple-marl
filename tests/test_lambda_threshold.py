"""Yaşayabilirlik ağırlığına göre müdahalesiz politikanın ve koşulsuz ikamenin maliyetlerini karşılaştırır."""

from __future__ import annotations

import json
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))
DAILY = yaml.safe_load((ROOT / "configs" / "baseline_daily.yaml").read_text(encoding="utf-8"))


def _cost(lam: float, action: int, base: dict = BASE) -> float:
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    cfg = json.loads(json.dumps(base))
    cfg["odul"]["viability_enabled"] = True
    cfg["odul"]["viability_weight"] = float(lam)
    env = IsnParallelEnv(cfg, info_sharing="local", seed=0)
    env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        _, rew, terms, _, _ = env.step({a: action for a in env.agents})
        total += -next(iter(rew.values()))
        done = (not env.agents) or all(terms.values())
    return total


def test_esik_lambda_6():
    """Üç günlük kararlarda ağırlık 5 iken B0, 6 iken B2 daha düşük maliyetlidir."""
    b2 = _cost(8.0, 3)
    assert b2 == pytest.approx(2404.8, abs=0.05)
    assert _cost(5.0, 3) == pytest.approx(b2, abs=0.05)
    assert _cost(5.0, 0) < b2
    assert _cost(6.0, 0) > b2


def test_b0_dogrusal_ve_kesisim():
    """Üç günlük karar aralığında iki maliyetin eşitlendiği ağırlığı hesaplar."""
    a0, a8 = _cost(0.0, 0), _cost(8.0, 0)
    assert a0 == pytest.approx(1734.0, abs=0.05)
    assert a8 == pytest.approx(2742.0, abs=0.05)
    slope = (a8 - a0) / 8.0
    assert slope == pytest.approx(126.0, abs=0.05)
    lam_star = (2404.8 - a0) / slope
    assert lam_star == pytest.approx(5.32, abs=0.02)


def test_gunluk_hat_esik_lambda_6():
    """Günlük kararlarda ağırlık 5 iken B0, 6 iken B2 daha düşük maliyetlidir."""
    b2 = _cost(8.0, 3, DAILY)
    assert b2 == pytest.approx(2364.0, abs=0.05)
    assert _cost(5.0, 3, DAILY) == pytest.approx(b2, abs=0.05)
    assert _cost(5.0, 0, DAILY) < b2
    assert _cost(6.0, 0, DAILY) > b2


def test_gunluk_hat_b0_dogrusal_ve_kesisim():
    """Günlük kararlarda iki maliyetin eşitlendiği ağırlığı hesaplar."""
    a0, a8 = _cost(0.0, 0, DAILY), _cost(8.0, 0, DAILY)
    assert a0 == pytest.approx(1626.0, abs=0.05)
    assert a8 == pytest.approx(2634.0, abs=0.05)
    slope = (a8 - a0) / 8.0
    assert slope == pytest.approx(126.0, abs=0.05)
    lam_star = (2364.0 - a0) / slope
    assert lam_star == pytest.approx(5.86, abs=0.02)
