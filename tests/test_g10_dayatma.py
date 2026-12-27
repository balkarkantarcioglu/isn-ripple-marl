"""Geleceği bilen planlayıcının g10 deneyindeki politika yörüngelerini aynı maliyetle üretebildiğini sınar."""

from __future__ import annotations

import pathlib
import sys

import pytest

pulp = pytest.importorskip("pulp")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tests"))

import run_campaign as RC  # noqa: E402
import test_g9_dayatma as G9  # noqa: E402

from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream  # noqa: E402
from isn_ripple.baselines.dp_central import solve_dp_central  # noqa: E402

SPEC = RC.load_spec(str(ROOT / "configs" / "campaign" / "g10.yaml"))
K = 2


def _cfg(key: str) -> dict:
    return RC.scenario_config(SPEC, next(s for s in SPEC["scenarios"] if s["key"] == key))


def _policy(name: str):
    if name == "B5":
        return RC._esik_policy("ikame", K), True
    if name == "B6":
        return RC._esik_policy("hiyerarsi", K), True
    return RC._ref_policy({"B0": "B0_noop", "B1": "B1_kural", "B2": "B2_greedy_substitute"}[name])


def _dayat(cfg: dict, pol: str, seed: int):
    from test_oracle_env import flows_from_trace
    fn, manual = _policy(pol)
    tr = G9.rollout(cfg, fn, manual, seed)
    c2 = dict(cfg)
    c2.setdefault("simülasyon", cfg["simulasyon"])
    fl = flows_from_trace(tr, c2)
    assert all(v >= 0 for v in list(fl["sup"].values()) + list(fl["prod"].values()))
    r = build_env_oracle(cfg, demand=tr["orders"], disrupt=True, fix_flows=fl)
    assert r["status"] == "Optimal", f"{pol}/{seed}: Verilen yörünge planlayıcının kısıtlarını karşılamıyor."
    assert r["total_cost"] == pytest.approx(tr["cost"], abs=0.05)
    assert r["df"] == tr["df"]
    return tr


PINS = {("det", 0, "B0"): 2634.0, ("det", 0, "B1"): 2364.0, ("det", 0, "B2"): 2364.0,
        ("det", 0, "B5"): 1869.6, ("det", 0, "B6"): 1869.6,
        ("emp", 0, "B0"): 2540.0, ("emp", 0, "B1"): 2131.6, ("emp", 0, "B2"): 2131.6,
        ("emp", 0, "B5"): 2042.2, ("emp", 0, "B6"): 2042.2,
        ("emp", 1, "B0"): 2665.0, ("emp", 1, "B1"): 2247.4, ("emp", 1, "B2"): 2247.4,
        ("emp", 1, "B5"): 1886.4, ("emp", 1, "B6"): 1886.4,
        ("poisson", 7, "B0"): 2481.0, ("poisson", 7, "B1"): 2367.8, ("poisson", 7, "B2"): 2366.8,
        ("poisson", 7, "B5"): 2040.6, ("poisson", 7, "B6"): 2040.6,
        ("partial", 1, "B0"): 2787.0, ("partial", 1, "B2"): 2247.4, ("partial", 1, "B5"): 1886.4}
CASES = ([("det", 0, p) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("emp", s, p) for s in (0, 1) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("poisson", 7, p) for p in ("B0", "B1", "B2", "B5", "B6")]
         + [("partial", 1, p) for p in ("B0", "B2", "B5")])


@pytest.mark.parametrize("scen,seed,pol", CASES)
def test_g10_yorunge_dayatma(scen, seed, pol):
    cfg = _cfg(scen)
    tr = _dayat(cfg, pol, seed)
    assert {k: v for k, v in demand_stream(cfg, seed).items() if v > 0} == tr["orders"]
    assert tr["cost"] == pytest.approx(PINS[(scen, seed, pol)], abs=0.05)


def test_det_esik_secimi():
    """Deterministik senaryoda her iki kuralın da 2 eşiğini seçtiğini doğrular."""
    cfg = _cfg("det")
    for aile in ("ikame", "hiyerarsi"):
        best, tablo = RC._tune_esik(cfg, aile, [500000, 500001])
        assert best == K and tablo["2"] == pytest.approx(1869.6, abs=1e-6)


def test_g10_det_serbest_dp_planlayici():
    cfg = _cfg("det")
    o = build_env_oracle(cfg, demand=demand_stream(cfg, 0), disrupt=True)
    assert solve_dp_central(cfg).total == pytest.approx(689.4, abs=0.05)
    assert o["total_cost"] == pytest.approx(689.4, abs=0.05)
