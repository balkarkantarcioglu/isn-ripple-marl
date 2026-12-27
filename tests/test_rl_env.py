"""Tek ajanlı ortamın arayüzünü ve koşulsuz ikamenin teslimatlara etkisini sınar."""

import pathlib

import pytest
import yaml

pytest.importorskip("gymnasium")
from isn_ripple.rl.gym_env import IsnGymEnv  # noqa: E402

CFG = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"


@pytest.fixture
def cfg():
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def test_env_api_and_episode(cfg):
    """Ortamın arayüzünü bir bölüm boyunca sınar."""
    env = IsnGymEnv(cfg, disrupt_active=True, seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (9,)
    assert env.action_space.n == 4
    steps, total_r, done = 0, 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (9,)
        total_r += r
        done = term or trunc
        steps += 1
        assert steps < 100
    print(f"\n[RL] adım sayısı={steps} toplam ödül={total_r:.0f} DF={info['demand_fulfillment']}")
    assert steps > 0


def test_env_deterministic_and_substitute_mitigates(cfg):
    """Aynı tohumla koşulsuz ikame sonuçlarının tekrarlanabildiğini doğrular."""
    def run():
        env = IsnGymEnv(cfg, disrupt_active=True, seed=0)
        env.reset(seed=0)
        done, info = False, {}
        while not done:
            _, _, term, trunc, info = env.step(3)
            done = term or trunc
        return info["demand_fulfillment"]

    a, b = run(), run()
    print(f"\n[RL] ilk çalıştırma={a} ikinci çalıştırma={b}")
    assert a == b, "Ortam aynı koşullarda farklı sonuçlar verdi."
    assert a > 100, f"İkame politikasıyla yaklaşık 114 siparişin zamanında karşılanması bekleniyordu. Sonuç {a}"
