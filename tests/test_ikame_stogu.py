"""İkame birimlerinin ortak stokta ve ayrı stokta tutulmasının etkisini sınar."""

import copy
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from isn_ripple.simulation.env import IsnSimulation  # noqa: E402


def _base():
    return yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))


def _ayri(cfg):
    c = copy.deepcopy(cfg)
    c.setdefault("envanter", {})["ikame_stogu"] = "ayri"
    return c


@pytest.mark.parametrize("disrupt,collab,tta", [(False, False, 0), (True, False, 0), (True, True, 0), (True, True, 28)])
def test_replikasyon_iki_modda_ayni(disrupt, collab, tta):
    a = IsnSimulation(_base(), seed=42, disrupt_active=disrupt, collaboration_active=collab, tta=tta).run()
    b = IsnSimulation(_ayri(_base()), seed=42, disrupt_active=disrupt, collaboration_active=collab, tta=tta).run()
    assert a["demand_fulfillment"] == b["demand_fulfillment"]


def test_replikasyon_pinleri_ayri_modda():
    c = _ayri(_base())
    assert IsnSimulation(c, seed=42, disrupt_active=False, collaboration_active=False).run()["demand_fulfillment"] == 114
    assert IsnSimulation(c, seed=42, disrupt_active=True, collaboration_active=False).run()["demand_fulfillment"] == 78
    assert IsnSimulation(c, seed=42, disrupt_active=True, collaboration_active=True, tta=0).run()["demand_fulfillment"] == 114
    assert IsnSimulation(c, seed=42, disrupt_active=True, collaboration_active=True, tta=28).run()["demand_fulfillment"] == 105


def _rastgele(seed):
    """Verilen tohumla ortamdan bağımsız olarak bekleme ve ikame arasında seçim yapar."""
    rng = np.random.default_rng(seed)

    def fn(obs, env):
        return {a: env.code_for("substitute" if rng.random() < 0.3 else "wait") for a in env.agents}
    return fn


@pytest.fixture(scope="module")
def g9():
    import run_campaign as RC
    spec = RC.load_spec(str(ROOT / "configs" / "campaign" / "g9.yaml"))
    return RC, spec


@pytest.mark.parametrize("scen", ["det", "emp", "hard2", "poisson", "tta14"])
def test_paylasmayan_politikalar_iki_modda_ayni(g9, scen):
    RC, spec = g9
    cfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == scen))
    pols = [("B0", *RC._ref_policy("B0_noop")), ("B2", *RC._ref_policy("B2_greedy_substitute")),
            ("B5_k4", RC._esik_policy("ikame", 4), True), ("B5_hep", RC._esik_policy("ikame", "hep"), True)]
    for seed in range(4):
        pols_s = pols + [("rastgele", _rastgele(seed), True)]
        for ad, fn, manual in pols_s:
            if ad == "rastgele":
                fa, fb = _rastgele(seed), _rastgele(seed)
            else:
                fa = fb = fn
            a = RC._episode_parallel(cfg, fa, seed, "local", manual)
            b = RC._episode_parallel(_ayri(cfg), fb, seed, "local", manual)
            assert a["cost"] == b["cost"], (scen, ad, seed)
            assert a["m1"] == b["m1"] and a["p"] == b["p"] and a["acts"] == b["acts"], (scen, ad, seed)


def test_ayri_modda_kural_kosulsuz_ikameye_esit_deterministikte(g9):
    RC, spec = g9
    cfg = _ayri(RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == "det")))
    f1, m1 = RC._ref_policy("B1_kural")
    f2, m2 = RC._ref_policy("B2_greedy_substitute")
    b1 = RC._episode_parallel(cfg, f1, 0, "local", m1)
    b2 = RC._episode_parallel(cfg, f2, 0, "local", m2)
    assert b1["cost"] == b2["cost"]


def test_gecersiz_deger():
    c = _base()
    c["envanter"]["ikame_stogu"] = "yanlis"
    with pytest.raises(ValueError):
        IsnSimulation(c, seed=0, disrupt_active=True, collaboration_active=True).run()
