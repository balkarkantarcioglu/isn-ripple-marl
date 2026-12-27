"""Kısmi karşılama ile ya hep ya hiç kuralını teslim edilen birimler ve kayıp cezaları açısından karşılaştırır.
Kayıp cezası kısmi karşılamada birim başına, ya hep ya hiç kuralında sipariş başına uygulanır.
"""

from __future__ import annotations

import copy
import pathlib

import pytest
import simpy
import yaml
from pydantic import ValidationError

from isn_ripple.config_schema import IsnConfig
from isn_ripple.simulation.env import IsnSimulation, _normalize_keys, make_metrics
from isn_ripple.simulation.metrics import MetricsCollector
from isn_ripple.topology.network import build_isn, fulfillment_mode
from isn_ripple.topology.nodes import Factory, Order

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG_ESKI = ROOT / "configs" / "baseline.yaml"
CFG_GUNLUK = ROOT / "configs" / "baseline_daily.yaml"
CFG_KISMI = ROOT / "configs" / "baseline_daily_partial.yaml"


def _yukle(p: pathlib.Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _ozet(config: dict, *, seed: int = 0, disrupt: bool = True) -> dict:
    return IsnSimulation(config, seed=seed, disrupt_active=disrupt).run()


def test_blok_yoksa_hep_ya_hic():
    assert fulfillment_mode({}) == "all_or_nothing"
    assert fulfillment_mode(_normalize_keys(_yukle(CFG_ESKI))) == "all_or_nothing"
    assert fulfillment_mode(_normalize_keys(_yukle(CFG_GUNLUK))) == "all_or_nothing"
    assert fulfillment_mode(_normalize_keys(_yukle(CFG_KISMI))) == "partial"


def test_gecersiz_mod_reddedilir():
    with pytest.raises(ValueError):
        fulfillment_mode({"karsilama": {"mode": "backorder"}})
    with pytest.raises(ValidationError):
        IsnConfig.model_validate({"karsilama": {"mode": "backorder"}})
    with pytest.raises(ValueError):
        MetricsCollector(lost_penalty_basis="siparis")


def test_ana_hat_pinleri_ve_ozet_sekli():
    """Birimlik siparişlerde birim ve sipariş sayılarının eşleştiğini doğrular."""
    cfg = _yukle(CFG_ESKI)
    ok, dis = _ozet(cfg, disrupt=False), _ozet(cfg, disrupt=True)
    assert (ok["demand_fulfillment"], dis["demand_fulfillment"]) == (114, 78)
    for r in (ok, dis):
        assert r["partial_orders"] == 0
        assert r["units_lost"] == r["lost_sales"]
        assert r["units_on_time"] == r["demand_fulfillment"]
        assert r["units_demanded"] == 117  # Ufuk boyunca üç müşterinin her biri 39 sipariş verir.
    assert ok["unit_fill_rate"] == pytest.approx(114 / 117, abs=1e-4)


def test_kismi_config_tek_farki_karsilama():
    """Günlük kararlar için kullanılan iki yapılandırma yalnızca karşılama kuralında ayrılır."""
    g, k = _yukle(CFG_GUNLUK), _yukle(CFG_KISMI)
    assert k["karsilama"] == {"mode": "partial"}
    k2 = copy.deepcopy(k)
    del k2["karsilama"]
    assert k2 == g, "Kısmi karşılama ayarları ile günlük karar ayarları yalnızca karsilama alanında farklı olmalı."


def test_ceza_tabani_konfigden_secilir():
    assert make_metrics(_normalize_keys(_yukle(CFG_GUNLUK))).lost_penalty_basis == "orders"
    assert make_metrics(_normalize_keys(_yukle(CFG_KISMI))).lost_penalty_basis == "units"


@pytest.mark.parametrize("disrupt, df", [(False, 114), (True, 78)])
def test_deterministik_kurguda_kismi_kural_ozdes(disrupt, df):
    cfg = _yukle(CFG_KISMI)
    assert cfg["stochasticity"] == "deterministic"
    r = _ozet(cfg, disrupt=disrupt)
    assert r["demand_fulfillment"] == df
    assert r["partial_orders"] == 0
    ref = _ozet(_yukle(CFG_GUNLUK), disrupt=disrupt)
    assert r == ref, "1 birimlik siparişlerde kısmi karşılama ile “ya hep ya hiç” kuralı aynı sonucu vermeli."


@pytest.mark.parametrize(
    "ad, aksiyon, manual, beklenen",
    [("B0_noop", 0, True, 2634.0), ("B2_ikame", 3, True, 2364.0), ("B1_kural", 0, False, 2360.4)],
)
def test_deterministik_gunluk_maliyet_pinleri_kismi_modda(ad, aksiyon, manual, beklenen):
    """Her sipariş bir birim olduğunda kısmi karşılama günlük maliyeti değiştirmez."""
    pytest.importorskip("pettingzoo")
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(_yukle(CFG_KISMI), seed=0, collab_manual=manual)
    env.reset(seed=0)
    toplam, bitti = 0.0, False
    while not bitti:
        _, odul, term, _, _ = env.step({a: aksiyon for a in env.agents})
        toplam += float(next(iter(odul.values())))
        bitti = (not env.agents) or all(term.values())
    assert env.metrics.lost_penalty_basis == "units"
    assert -toplam == pytest.approx(beklenen, abs=1e-6), f"{ad} için kısmi karşılama sonucu kayıtlı değerle uyuşmadı."


def _fabrika(mode: str, *, p: int, m1: int, collab_open: bool = False, basis="orders"):
    env = simpy.Environment()
    metrics = MetricsCollector(lt_expected_max=5, lost_penalty_basis=basis)

    class _Net:
        class supplier:
            is_disrupted = collab_open
        factories = []

    f = Factory(env, _Net, 0, reorder_point_s=2, target_inventory_S=4, initial_stock=0,
                lt_supplier_factory=2, lt_factory_customer=4, metrics=metrics,
                collaboration_active=collab_open, tta=0, disrupt_start_day=0, fulfillment=mode)
    f.p_inventory, f.m1_inventory = p, m1
    return env, f, metrics


def _siparis(qty: int) -> Order:
    return Order(order_id=1, customer_id=0, placed_at=0.0, quantity=qty)


def test_hep_ya_hic_buyuk_siparis_tumuyle_kayip():
    env, f, m = _fabrika("all_or_nothing", p=2, m1=4)
    m.record_demand(_siparis(3))
    f.receive_order_from_customer(_siparis(3))
    env.run(until=10)
    assert (f.p_inventory, f.m1_inventory) == (2, 4), "“Ya hep ya hiç” kuralında karşılanamayan sipariş stoku değiştirmemeli."
    s = m.summary()
    assert (s["lost_sales"], s["partial_orders"]) == (1, 0)
    assert (s["units_lost"], s["units_on_time"]) == (3, 0)
    assert m.lost_penalty_count == 1


def test_kismi_karsilama_pden_teslim_kalan_kayip():
    env, f, m = _fabrika("partial", p=2, m1=4, basis="units")
    m.record_demand(_siparis(3))
    f.receive_order_from_customer(_siparis(3))
    env.run(until=10)
    assert f.p_inventory == 1, "Tek çağrıda ürün stokundan 2 birim çıkmalı ve M1 ile 1 birim ürün yenilenmeli."
    assert f.m1_inventory == 3
    s = m.summary()
    assert s["demand_fulfillment"] == 0, "Kısmen karşılanan sipariş DF hesabına katılmamalı."
    assert (s["lost_sales"], s["partial_orders"]) == (0, 1)
    assert (s["units_demanded"], s["units_on_time"], s["units_lost"]) == (3, 2, 1)
    assert s["unit_fill_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["total_orders"] == 1
    assert m.lost_penalty_count == 1, "Karşılanamayan 1 birim için ceza uygulanmalı."
    assert (f.lost_orders, f.lost_units) == (1, 1)


def test_kismi_karsilama_isbirligi_penceresinde_m1_tamamlar():
    """Üç birimlik siparişin bir birimi stoktan, biri üretimden karşılanır ve biri kaybolur."""
    env, f, m = _fabrika("partial", p=1, m1=1, collab_open=True, basis="units")
    m.record_demand(_siparis(3))
    f.receive_order_from_customer(_siparis(3))
    env.run(until=10)
    assert (f.p_inventory, f.m1_inventory) == (0, 0)
    assert len(m.deliveries) == 1 and m.deliveries[0].quantity == 2 and not m.deliveries[0].full
    assert (m.units_on_time, m.units_lost, m.partial_orders) == (2, 1, 1)


def test_kismi_karsilama_tam_teslim_dfye_girer():
    env, f, m = _fabrika("partial", p=4, m1=4, basis="units")
    m.record_demand(_siparis(3))
    f.receive_order_from_customer(_siparis(3))
    env.run(until=10)
    s = m.summary()
    assert (s["demand_fulfillment"], s["partial_orders"], s["units_lost"]) == (1, 0, 0)
    assert s["unit_fill_rate"] == 1.0


def test_kismi_karsilama_hic_stok_yoksa_tam_kayip():
    env, f, m = _fabrika("partial", p=0, m1=0, basis="units")
    m.record_demand(_siparis(2))
    f.receive_order_from_customer(_siparis(2))
    env.run(until=10)
    s = m.summary()
    assert (s["lost_sales"], s["partial_orders"], s["units_lost"]) == (1, 0, 2)
    assert m.lost_penalty_count == 2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ampirik_senaryoda_fill_rate_dusmez(seed):
    g, k = _yukle(CFG_GUNLUK), _yukle(CFG_KISMI)
    g["stochasticity"] = k["stochasticity"] = "empirical"
    a, b = _ozet(g, seed=seed), _ozet(k, seed=seed)
    assert a["units_demanded"] == b["units_demanded"], "Aynı tohum aynı talep gerçekleşmesini vermeli."
    assert a["partial_orders"] == 0 and b["partial_orders"] > 0
    assert b["unit_fill_rate"] >= a["unit_fill_rate"]
    assert b["units_lost"] <= a["units_lost"]
    # Ufuk sonunda yolda olan birimler de talep hesabına girer.
    for r in (a, b):
        yolda = r["units_demanded"] - r["units_on_time"] - r["units_lost"]
        assert 0 <= yolda <= 9, "Ufuk sonunda yoldaki miktar son talep döneminin sınırları içinde kalmalı."


def test_build_isn_fulfillment_config_ten_okur():
    cfg = _normalize_keys(_yukle(CFG_KISMI))
    env = simpy.Environment()
    net = build_isn(env, cfg, make_metrics(cfg), seed=0)
    assert all(f.fulfillment == "partial" for f in net.factories)
