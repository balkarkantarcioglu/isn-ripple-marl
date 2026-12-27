"""Bir senaryoyu verilen politikayla çalıştırıp günlük stokları ve maliyet kalemlerini almak için ortak işlevler sunar."""

from __future__ import annotations

import copy
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

KAMPANYA = "g10"


def ayar(senaryo: str = "det") -> dict:
    """Senaryonun ayarlarını deney tanımından okur."""
    from run_campaign import load_spec, scenario_config
    spec = load_spec(str(ROOT / "configs" / "campaign" / f"{KAMPANYA}.yaml"))
    sc = next(s for s in spec["scenarios"] if s["key"] == senaryo)
    return copy.deepcopy(scenario_config(spec, sc))


def izle(politika: str, kesinti: bool = True, tta: int = 0):
    """Deterministik senaryoyu verilen politikayla çalıştırır ve günlük kaydını döndürür."""
    from isn_ripple.viz.trace import record_trace
    return record_trace(ayar("det"), policy=politika, seed=0, disrupt_active=kesinti, tta=tta)


def maliyet_kalemleri(iz) -> dict:
    """Günlük kayıttaki maliyeti kalemlerine ayırır."""
    d = {"tasima": float(np.sum(iz.daily_cost_hold)), "kayip": float(np.sum(iz.daily_cost_lost)),
         "ikame": float(np.sum(iz.daily_cost_sub)), "yasayabilirlik": float(np.sum(iz.daily_cost_viab))}
    assert abs(sum(d.values()) - float(iz.total_cost)) < 1e-6, (d, iz.total_cost)
    return d
