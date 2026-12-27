"""Çok ajanlı ortamın PettingZoo arayüzünü ve koşulsuz ikame sonuçlarını sınar."""

import pathlib

import pytest
import yaml

pytest.importorskip("pettingzoo")
from pettingzoo.test import parallel_api_test  # noqa: E402

from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402

CFG = pathlib.Path(__file__).parent.parent / "configs" / "baseline.yaml"


@pytest.fixture
def cfg():
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


@pytest.mark.parametrize("info_sharing", ["local", "shared"])
def test_parallel_api(cfg, info_sharing):
    """Her iki bilgi düzeninde de paralel ortam arayüzünü sınar."""
    env = IsnParallelEnv(cfg, info_sharing=info_sharing)
    parallel_api_test(env, num_cycles=200)


def test_three_agents_substitute_mitigates(cfg):
    """Üç ajanın da ikame seçtiği durumda karşılanan sipariş sayısını doğrular."""
    env = IsnParallelEnv(cfg)
    obs, _ = env.reset(seed=0)
    done, info = False, {}
    while not done:
        obs, rew, terms, truncs, info = env.step({a: 3 for a in env.agents})
        done = (not env.agents) or all(terms.values())
    df = list(info.values())[0]["demand_fulfillment"]
    print(f"\n[MARL] 3 ajan, koşulsuz ikame DF={df}")
    assert df > 100
