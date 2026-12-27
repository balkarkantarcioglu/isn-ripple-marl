"""Tedarik ağı simülasyonunu kurar ve sonuçlarını özetler."""

from __future__ import annotations

import unicodedata

import simpy

from ..topology.network import build_isn, fulfillment_mode
from .metrics import MetricsCollector


def make_metrics(config: dict) -> MetricsCollector:
    """Karşılama kuralına uygun ölçüleri toplayacak nesneyi oluşturur."""
    basis = "units" if fulfillment_mode(config) == "partial" else "orders"
    return MetricsCollector(lt_expected_max=config["lead_time"]["lt_expected_max"],
                            lost_penalty_basis=basis)


def _normalize_keys(d: dict) -> dict:
    """Metin anahtarlarını ASCII biçimine dönüştürür. Sayısal talep anahtarlarını korur."""
    out = {}
    for k, v in d.items():
        if isinstance(k, str):
            k = unicodedata.normalize("NFKD", k).encode("ascii", "ignore").decode("ascii")
        out[k] = _normalize_keys(v) if isinstance(v, dict) else v
    return out


_KARAR_DEFAULTS = {"step_days": 3, "phase_feature": False, "b1_loop_days": 1}


def decision_settings(config: dict) -> dict:
    """Eksik karar ayarlarını varsayılan değerlerle tamamlar."""
    k = dict(_KARAR_DEFAULTS)
    k.update(config.get("karar", {}) or {})
    k["step_days"] = int(k["step_days"])
    k["b1_loop_days"] = int(k["b1_loop_days"])
    k["phase_feature"] = bool(k["phase_feature"])
    if k["step_days"] < 1 or k["b1_loop_days"] < 1:
        raise ValueError("karar.step_days ve karar.b1_loop_days >= 1 olmalı")
    return k


class IsnSimulation:
    """Ivanov (2026) replikasyonu için ağı ve simülasyon ortamını bir araya getirir."""

    def __init__(self, config, seed=42, *, disrupt_active=True, collaboration_active=False, tta=0):
        self.config = _normalize_keys(config)
        self.seed = seed
        self.disrupt_active = disrupt_active
        self.collaboration_active = collaboration_active
        self.tta = tta
        self.env = simpy.Environment()
        self.metrics = make_metrics(self.config)
        self.network = build_isn(
            env=self.env, config=self.config, metrics=self.metrics,
            disrupt_active=disrupt_active, collaboration_active=collaboration_active, tta=tta,
            seed=seed,
        )

    def run(self) -> dict:
        """Simülasyonu belirlenen süre boyunca çalıştırıp sonuçları özetler."""
        horizon = self.config["simulasyon"]["sim_horizon_days"]
        self.env.run(until=horizon)
        return self.metrics.summary()
