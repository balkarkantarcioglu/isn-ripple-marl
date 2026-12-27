"""Ortak tedarikçiyi, fabrikaları ve müşterileri aynı simülasyon ağında birleştirir.
İş birliği açıksa kararları paylaşım öncelikli kural veya dışarıdan bir ajan verir."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import simpy

from ..simulation.collaboration import CollaborationController
from ..simulation.stochasticity import build_stoch_model
from .nodes import (
    DOGRUDAN_URETIM_MODES,
    FULFILLMENT_MODES,
    IKAME_STOGU_MODES,
    KAYIP_TEDARIK_MODES,
    P_YENILEME_MODES,
    PENCERE_MODES,
    Customer,
    Factory,
    Supplier,
)
from ..simulation.collaboration import B1_ZAMAN_MODES


def ikame_stogu(config: dict) -> str:
    """İkame malzemesinin ortak stokta mı yoksa ayrı mı tutulacağını belirler."""
    val = str((config.get("envanter", {}) or {}).get("ikame_stogu", IKAME_STOGU_MODES[0]))
    if val not in IKAME_STOGU_MODES:
        raise ValueError(f"envanter.ikame_stogu {val!r} geçersiz. Geçerli değerler: {IKAME_STOGU_MODES}")
    return val


def fulfillment_mode(config: dict) -> str:
    """Sipariş karşılama kuralını okur. Varsayılan kural siparişin tamamının karşılanmasını gerektirir."""
    blok = config.get("karsilama", {}) or {}
    mode = str(blok.get("mode", "all_or_nothing"))
    if mode not in FULFILLMENT_MODES:
        raise ValueError(f"karsilama.mode {mode!r} geçersiz. Geçerli değerler: {FULFILLMENT_MODES}")
    return mode


_MODEL_OPTIONS = {
    ("uretim", "p_yenileme"): P_YENILEME_MODES,
    ("uretim", "dogrudan_uretim"): DOGRUDAN_URETIM_MODES,
    ("karar", "b1_zaman"): B1_ZAMAN_MODES,
    ("disrupsiyon", "pencere_baslangici"): PENCERE_MODES,
    ("envanter", "kayip_tedarik"): KAYIP_TEDARIK_MODES,
    ("envanter", "toparlanma_kontrolu"): (False, True),
}


def model_options(config: dict) -> dict:
    """Üretim, stok yenileme ve kesinti ayarlarını doğrular."""
    out = {}
    for (blok, key), allowed in _MODEL_OPTIONS.items():
        b = config.get(blok, {}) or {}
        val = b.get(key, allowed[0])
        if isinstance(allowed[0], bool):
            if not isinstance(val, bool):
                raise ValueError(f"{blok}.{key} {val!r} geçersiz. true veya false kullanın.")
        elif val not in allowed:
            raise ValueError(f"{blok}.{key} {val!r} geçersiz. Geçerli değerler: {allowed}")
        out[key] = val
    return out


EYLEM_KUMESI_MODES = ("dort", "bekle_ikame")
MERKEZI_EYLEM_MODES = ("ortak", "firma_basina")
ILK_BOLUM_MODES = ("egitim_tohumu", "akistan")

_G9_OPTIONS = {
    ("karar", "eylem_kumesi"): EYLEM_KUMESI_MODES,
    ("karar", "merkezi_eylem"): MERKEZI_EYLEM_MODES,
    ("karar", "uyum_herkese"): (False, True),
    ("gozlem", "yoldaki"): (False, True),
    ("gozlem", "butce_varis"): (False, True),
    ("stokastisite", "ilk_bolum"): ILK_BOLUM_MODES,
}


def g9_options(config: dict) -> dict:
    """Eylem, gözlem ve rastgele sayı akışı seçeneklerini doğrular. Uyum süresini gün cinsinden verir."""
    out = {}
    for (blok, key), allowed in _G9_OPTIONS.items():
        b = config.get(blok, {}) or {}
        val = b.get(key, allowed[0])
        if isinstance(allowed[0], bool):
            if not isinstance(val, bool):
                raise ValueError(f"{blok}.{key} {val!r} geçersiz. true veya false kullanın.")
        elif val not in allowed:
            raise ValueError(f"{blok}.{key} {val!r} geçersiz. Geçerli değerler: {allowed}")
        out[key] = val
    tta = (config.get("tta", {}) or {}).get("uyum_suresi", 0)
    if isinstance(tta, bool) or not isinstance(tta, int) or tta < 0:
        raise ValueError(f"tta.uyum_suresi {tta!r} geçersiz; >= 0 tam sayı")
    out["uyum_suresi"] = int(tta)
    return out


@dataclass
class IsnNetwork:
    """Tedarikçiyi, fabrikaları ve müşterileri bir arada tutar."""
    env: simpy.Environment
    supplier: Optional[Supplier] = None
    factories: list = field(default_factory=list)
    customers: list = field(default_factory=list)
    collaboration: Optional[CollaborationController] = None


def build_isn(env, config, metrics, *, disrupt_active=True, collaboration_active=False,
              tta=0, collab_manual=False, seed=None, on_transfer=None):
    """Ağdaki düğümleri ve varsa iş birliği denetleyicisini oluşturur."""
    stoch = build_stoch_model(config, seed)
    fulfillment = fulfillment_mode(config)
    opt = model_options(config)
    network = IsnNetwork(env=env)
    network.supplier = Supplier(
        env=env, network=network,
        disrupt_start_day=config["disrupsiyon"]["disrupt_start_day"],
        disrupt_recovery_duration=config["disrupsiyon"]["disrupt_recovery_duration"],
        disrupt_active=disrupt_active,
        stoch=stoch,
        lost_order=opt["kayip_tedarik"],
        recovery_check=opt["toparlanma_kontrolu"],
    )
    network.factories = [
        Factory(
            env=env, network=network, factory_id=i,
            reorder_point_s=config["envanter"]["reorder_point_s"],
            target_inventory_S=config["envanter"]["target_inventory_S"],
            initial_stock=config["envanter"]["initial_stock"],
            lt_supplier_factory=config["lead_time"]["lt_supplier_factory"],
            lt_factory_customer=config["lead_time"]["lt_factory_customer"],
            metrics=metrics,
            collaboration_active=collaboration_active,
            tta=tta,
            disrupt_start_day=config["disrupsiyon"]["disrupt_start_day"],
            stoch=stoch,
            fulfillment=fulfillment,
            p_replenish=opt["p_yenileme"],
            direct_production=opt["dogrudan_uretim"],
            window_start=opt["pencere_baslangici"],
            sub_stock=ikame_stogu(config),
        )
        for i in range(config["topoloji"]["n_firms"])
    ]
    network.customers = [
        Customer(env=env, network=network, customer_id=i, factory_id=i,
                 demand_period_days=config["talep"]["demand_period_days"], stoch=stoch)
        for i in range(config["topoloji"]["n_markets"])
    ]
    if collaboration_active:
        uret = config.get("uretim", config.get("üretim", {}))
        karar = config.get("karar", {}) or {}
        network.collaboration = CollaborationController(
            env=env, network=network,
            lt_factory_factory=config["lead_time"]["lt_factory_factory"],
            disrupt_start_day=config["disrupsiyon"]["disrupt_start_day"],
            tta=tta, manual=collab_manual,
            sub_capacity=uret.get("substitute_capacity_per_period"),
            sub_reset_period=config["talep"]["demand_period_days"],
            on_transfer=on_transfer,
            loop_days=int(karar.get("b1_loop_days", 1)),
            b1_timing=opt["b1_zaman"],
            window_start=opt["pencere_baslangici"],
        )
    return network
