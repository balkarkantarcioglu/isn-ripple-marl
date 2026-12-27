"""Merkezi ajan ile çok ajanlı ortamın ortak eylem ve gözlem seçeneklerini tanımlar."""

from __future__ import annotations

import numpy as np

from ..topology.network import g9_options

_ACTIONS = {0: "wait", 1: "share", 2: "boost", 3: "substitute"}
_ACTIONS_BEKLE_IKAME = {0: "wait", 1: "substitute"}
# Kayıt kodları eylem kümesinden bağımsızdır.
MECH_CODE = {"wait": 0, "share": 1, "boost": 2, "substitute": 3}


def action_table(config) -> dict:
    """Seçilen eylem kümesindeki sıra numaralarını mekanizma adlarıyla eşleştirir."""
    return _ACTIONS_BEKLE_IKAME if g9_options(config)["eylem_kumesi"] == "bekle_ikame" else _ACTIONS


def transit_buckets(entries, now: float, n_slots: int) -> list[float]:
    """Yoldaki miktarları varışa kalan gün sayısına göre toplar. İlk grup bugün gelecek birimleri içerir."""
    out = [0.0] * n_slots
    for arr, q in entries:
        k = int(np.ceil(arr - now - 1e-9))
        out[min(max(k, 0), n_slots - 1)] += float(q)
    return out


def transit_slots(config) -> tuple[int, int]:
    """Tedarik ve iş birliği teslimatları için gün gruplarının sayısını verir. Son grup daha geç varışları da kapsar."""
    lt = config["lead_time"]
    l_sup = int(np.ceil(float(lt.get("lt_expected_max", lt["lt_supplier_factory"]))))
    l_col = int(np.ceil(float(lt["lt_factory_factory"])))
    return l_sup + 1, l_col + 1


def has_budget(config) -> bool:
    uret = config.get("uretim", config.get("üretim", {})) or {}
    return uret.get("substitute_capacity_per_period") is not None


def arrival_budget_obs(collab, now: float) -> list[float]:
    """Yeni isteğin varacağı dönemde kalan ikame kapasitesini ve varış gününün sıfırdan başlayan sıra numarasını verir."""
    cap = float(collab.sub_capacity)
    per = int(collab.sub_reset_period)
    arr = float(now) + float(collab.lt_ff)
    k = int(np.ceil(arr / per - 1e-9)) - 1
    used = 0.0
    for entries in collab.in_transit.values():
        for a, q in entries:
            if int(np.ceil(float(a) / per - 1e-9)) - 1 == k:
                used += float(q)
    return [max(0.0, cap - used), float((int(round(arr)) - 1) % per)]
