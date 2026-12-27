"""Tedarikçi, fabrika ve müşteri süreçlerini SimPy ile tanımlar.
Bir birim ürünü üretmek için bir birim malzeme gerekir.
Kısmi karşılamada yalnız teslim edilemeyen miktar kayıp sayılır."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import simpy  # noqa: F401  (tip ipuçları / ortam referansı için)

from ..simulation.stochasticity import StochModel

FULFILLMENT_MODES = ("all_or_nothing", "partial")

P_YENILEME_MODES = ("tek_birim", "sevk_kadar", "hedefe_tamamla")
DOGRUDAN_URETIM_MODES = ("pencerede", "her_zaman")
PENCERE_MODES = ("sabit", "gercek")
KAYIP_TEDARIK_MODES = ("kayitta_kalir", "dusulur")
IKAME_STOGU_MODES = ("ortak", "ayri")

_DETERMINISTIC = StochModel("deterministic", rng=None, mean_order_size=0.0,
                            disrupt_window=0.0, lt_shape_k=0.0)


@dataclass
class Order:
    """Müşterinin fabrikaya verdiği siparişin bilgilerini tutar."""
    order_id: int
    customer_id: int
    placed_at: float
    quantity: int = 1


class Supplier:
    """Ortak tedarikçi fabrikalara malzeme sağlar. Kesinti sırasında tedarik durur."""

    def __init__(self, env, network, disrupt_start_day, disrupt_recovery_duration,
                 disrupt_active=True, *, stoch: Optional[StochModel] = None,
                 lost_order: str = "kayitta_kalir", recovery_check: bool = False):
        self.env = env
        self.network = network
        self.disrupt_start_day = disrupt_start_day
        self.disrupt_recovery_duration = disrupt_recovery_duration
        self.disrupt_active = disrupt_active
        self.stoch = stoch or _DETERMINISTIC
        self.is_disrupted = False
        self.disrupted_since: Optional[float] = None
        if lost_order not in KAYIP_TEDARIK_MODES:
            raise ValueError(f"envanter.kayip_tedarik {lost_order!r} geçersiz. Geçerli değerler: {KAYIP_TEDARIK_MODES}")
        self.lost_order = lost_order
        self.recovery_check = bool(recovery_check)
        self.in_transit: dict[int, list] = {}
        self.env.process(self._disrupt_manager())

    def _disrupt_manager(self):
        if not self.disrupt_active:
            return
        yield self.env.timeout(self.stoch.disrupt_start(self.disrupt_start_day))
        self.is_disrupted = True
        self.disrupted_since = float(self.env.now)
        yield self.env.timeout(self.disrupt_recovery_duration)
        self.is_disrupted = False
        if self.recovery_check:
            # Bu denetim, sevkiyat yapamayan firmaların tedarik yeniden başladığında sipariş verebilmesini sağlar.
            for f in self.network.factories:
                f._check_m1_reorder()

    def receive_order(self, factory_id, quantity, lt_days):
        return self.env.process(self._fulfill(factory_id, quantity, lt_days))

    def _fulfill(self, factory_id, quantity, lt_days):
        # Kayıtta kalan kayıp siparişler stok konumunu yüksek göstererek yeni siparişi geciktirebilir.
        if self.is_disrupted:
            self._lost(factory_id, quantity)
            return
        lt = self.stoch.lead_time(lt_days)
        entry = [float(self.env.now) + float(lt), int(quantity)]
        lst = self.in_transit.setdefault(int(factory_id), [])
        lst.append(entry)
        yield self.env.timeout(lt)
        for k, e in enumerate(lst):
            if e is entry:
                del lst[k]
                break
        if self.is_disrupted:
            self._lost(factory_id, quantity)
            return
        self.network.factories[factory_id].receive_m1(quantity)

    def _lost(self, factory_id, quantity):
        if self.lost_order == "dusulur":
            self.network.factories[factory_id].pending_m1_orders -= quantity


class Factory:
    """Fabrika malzemeyi ürüne dönüştürür ve müşteri siparişlerini karşılar."""

    def __init__(self, env, network, factory_id, reorder_point_s, target_inventory_S,
                 initial_stock, lt_supplier_factory, lt_factory_customer, metrics,
                 *, collaboration_active=False, tta=0, disrupt_start_day=58,
                 stoch: Optional[StochModel] = None, fulfillment: str = "all_or_nothing",
                 p_replenish: str = "tek_birim", direct_production: str = "pencerede",
                 window_start: str = "sabit", sub_stock: str = "ortak"):
        self.env = env
        self.network = network
        self.factory_id = factory_id
        self.stoch = stoch or _DETERMINISTIC
        if fulfillment not in FULFILLMENT_MODES:
            raise ValueError(f"fulfillment {fulfillment!r} geçersiz. Geçerli değerler: {FULFILLMENT_MODES}")
        self.fulfillment = fulfillment
        for name, val, allowed in (("uretim.p_yenileme", p_replenish, P_YENILEME_MODES),
                                   ("uretim.dogrudan_uretim", direct_production, DOGRUDAN_URETIM_MODES),
                                   ("disrupsiyon.pencere_baslangici", window_start, PENCERE_MODES)):
            if val not in allowed:
                raise ValueError(f"{name} {val!r} geçersiz. Geçerli değerler: {allowed}")
        self.p_replenish = p_replenish
        self.direct_production = direct_production
        self.window_start = window_start
        if sub_stock not in IKAME_STOGU_MODES:
            raise ValueError(f"envanter.ikame_stogu {sub_stock!r} geçersiz. Geçerli değerler: {IKAME_STOGU_MODES}")
        self._sub_ayri = sub_stock == "ayri"
        self.sub_inventory = 0
        self.s = reorder_point_s
        self.S = target_inventory_S
        self.lt_sf = lt_supplier_factory
        self.lt_fc = lt_factory_customer
        self.metrics = metrics
        self.m1_inventory = initial_stock
        self.p_inventory = initial_stock
        self.p_target = initial_stock
        self.pending_m1_orders = 0
        self.lost_orders = 0
        self.lost_units = 0
        self.collaboration_active = collaboration_active
        self.tta = tta
        self.disrupt_start_day = disrupt_start_day
        self.pending_collab = 0

    @property
    def m1_inventory(self):
        """Üretimde kullanılabilecek ortak malzeme ile ikame malzemesinin toplamını verir."""
        return self._m1 + self.sub_inventory

    @m1_inventory.setter
    def m1_inventory(self, yeni):
        if not self._sub_ayri or not hasattr(self, "_m1"):
            self._m1 = yeni - getattr(self, "sub_inventory", 0)
            return
        delta = yeni - (self._m1 + self.sub_inventory)
        if delta >= 0:
            self._m1 += delta
            return
        tuket = -delta                       # Üretimde önce ikame malzemesi tüketilir.
        a = min(self.sub_inventory, tuket)
        self.sub_inventory -= a
        self._m1 -= tuket - a

    def shareable_m1(self):
        """Başka firmalara verilebilecek ortak malzeme stokunu verir."""
        return self._m1

    def give_shared(self, qty):
        """Paylaşılan miktarı yalnızca ortak malzeme stokundan düşer."""
        self._m1 -= qty

    def receive_substitute(self, qty):
        """İkame malzemesini seçilen kurala göre ortak veya ayrı stoka ekler."""
        if self._sub_ayri:
            self.sub_inventory += qty
        else:
            self._m1 += qty

    def _collab_window_open(self):
        sup = self.network.supplier
        if not (self.collaboration_active and sup.is_disrupted):
            return False
        start = sup.disrupted_since if self.window_start == "gercek" else self.disrupt_start_day
        return self.env.now >= start + self.tta

    def _direct_production_allowed(self):
        """Ürün stoku yetmediğinde doğrudan üretime izin verilip verilmediğini belirler."""
        return self.direct_production == "her_zaman" or self._collab_window_open()

    def receive_order_from_customer(self, order):
        if self.p_replenish == "hedefe_tamamla":
            return self._receive_order_tamamla(order)
        if self.fulfillment == "partial":
            return self._receive_order_partial(order)
        if self.p_inventory >= order.quantity:
            self.p_inventory -= order.quantity
            self.env.process(self._deliver_to_customer(order))
            self._try_replenish_p(order.quantity)
        elif self._direct_production_allowed() and self.m1_inventory >= order.quantity:
            # Bu durumda siparişin tamamı tek kaynaktan karşılanır.
            self.m1_inventory -= order.quantity
            self.env.process(self._deliver_to_customer(order))
            self._check_m1_reorder()
        else:
            self.lost_orders += 1
            self.lost_units += order.quantity
            self.metrics.record_lost_sale(self.factory_id, order)

    def _receive_order_partial(self, order):
        """Siparişin karşılanabilen kısmını sevk eder ve kalan birimleri kayıp sayar."""
        remaining = int(order.quantity)
        delivered = 0
        from_p = min(self.p_inventory, remaining)
        if from_p > 0:
            self.p_inventory -= from_p
            delivered += from_p
            remaining -= from_p
        from_m1 = 0
        if remaining > 0 and self._direct_production_allowed():
            from_m1 = min(self.m1_inventory, remaining)
            if from_m1 > 0:
                self.m1_inventory -= from_m1
                delivered += from_m1
                remaining -= from_m1
        if delivered > 0:
            self.env.process(self._deliver_to_customer(order, delivered))
        if from_p > 0:
            self._try_replenish_p(from_p)
        elif from_m1 > 0:
            self._check_m1_reorder()
        if remaining > 0:
            self.lost_orders += 1
            self.lost_units += remaining
            self.metrics.record_lost_sale(self.factory_id, order, units=remaining)

    def _top_up_p(self):
        k = min(max(0, self.p_target - self.p_inventory), self.m1_inventory)
        if k > 0:
            self.m1_inventory -= k
            self.p_inventory += k

    def on_m1_inflow(self):
        """Hedefe tamamlama kuralı geçerliyse malzeme girişinden sonra ürün stokunu yeniler."""
        if self.p_replenish == "hedefe_tamamla":
            self._top_up_p()
            self._check_m1_reorder()

    def _receive_order_tamamla(self, order):
        q = int(order.quantity)
        if self.fulfillment == "partial":
            from_p = min(self.p_inventory, q)
            self.p_inventory -= from_p
            rem = q - from_p
            from_m1 = 0
            if rem > 0 and self._direct_production_allowed():
                from_m1 = min(self.m1_inventory, rem)
                self.m1_inventory -= from_m1
                rem -= from_m1
            delivered = q - rem
            if delivered > 0:
                self.env.process(self._deliver_to_customer(order, delivered))
            if rem > 0:
                self.lost_orders += 1
                self.lost_units += rem
                self.metrics.record_lost_sale(self.factory_id, order, units=rem)
        elif self.p_inventory >= q:
            self.p_inventory -= q
            self.env.process(self._deliver_to_customer(order))
        elif self._direct_production_allowed() and self.m1_inventory >= q:
            self.m1_inventory -= q
            self.env.process(self._deliver_to_customer(order))
        else:
            self.lost_orders += 1
            self.lost_units += q
            self.metrics.record_lost_sale(self.factory_id, order)
            return
        self._top_up_p()
        self._check_m1_reorder()

    def _deliver_to_customer(self, order, quantity=None):
        yield self.env.timeout(self.stoch.lead_time(self.lt_fc))
        self.metrics.record_delivery(self.factory_id, order, self.env.now, quantity=quantity)

    def _try_replenish_p(self, shipped=1):
        """Sevkiyattan sonra ürün stokunu yeniler ve malzeme siparişi gerekip gerekmediğini denetler."""
        k = 1 if self.p_replenish == "tek_birim" else int(shipped)
        k = min(k, self.m1_inventory)
        if k >= 1:
            self.m1_inventory -= k
            self.p_inventory += k
            self._check_m1_reorder()

    def _check_m1_reorder(self):
        if self._collab_window_open():
            return
        position = self.m1_inventory + self.pending_m1_orders
        if position <= self.s:
            qty_to_order = self.S - position
            self.pending_m1_orders += qty_to_order
            self.network.supplier.receive_order(self.factory_id, qty_to_order, self.lt_sf)

    def receive_m1(self, quantity):
        """Tedarikçiden gelen malzemeyi stoka ekler."""
        self.m1_inventory += quantity
        self.pending_m1_orders -= quantity
        if quantity > 0:
            self.on_m1_inflow()

    def receive_collab_m1(self, quantity):
        """İş birliği yoluyla gelen malzemeyi teslim alır."""
        self.m1_inventory += quantity
        self.pending_collab -= quantity


class Customer:
    """Müşteri her talep döneminde sipariş miktarını belirler. Miktar sıfırsa sipariş vermez."""

    def __init__(self, env, network, customer_id, factory_id, demand_period_days,
                 *, stoch: Optional[StochModel] = None):
        self.env = env
        self.network = network
        self.customer_id = customer_id
        self.factory_id = factory_id
        self.demand_period_days = demand_period_days
        self.stoch = stoch or _DETERMINISTIC
        self.order_counter = 0
        self.env.process(self._place_orders())

    def _place_orders(self):
        while True:
            yield self.env.timeout(self.demand_period_days)
            quantity = self.stoch.order_quantity(1)
            if quantity <= 0:
                continue
            self.order_counter += 1
            order = Order(self.customer_id * 10000 + self.order_counter, self.customer_id,
                          self.env.now, quantity=quantity)
            factory = self.network.factories[self.factory_id]
            factory.metrics.record_demand(order)
            factory.receive_order_from_customer(order)
