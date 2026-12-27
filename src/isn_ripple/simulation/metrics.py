"""Siparişleri, teslimatları ve kayıpları hem sipariş hem de birim düzeyinde izler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..topology.nodes import Order


@dataclass
class DeliveryRecord:
    factory_id: int
    customer_id: int
    order_id: int
    placed_at: float
    delivered_at: float
    on_time: bool
    quantity: int = 1
    full: bool = True


class MetricsCollector:
    """Simülasyon boyunca talep ve teslimat kayıtlarını toplar."""

    def __init__(self, lt_expected_max: int = 5, lost_penalty_basis: str = "orders"):
        if lost_penalty_basis not in ("orders", "units"):
            raise ValueError("lost_penalty_basis 'orders' ya da 'units' olmalı")
        self.lt_expected_max = lt_expected_max
        # Tam karşılama kuralında ceza sipariş başına, kısmi karşılamada birim başına hesaplanır.
        self.lost_penalty_basis = lost_penalty_basis
        self.deliveries: list[DeliveryRecord] = []
        self.lost_sales: list[tuple[int, int]] = []
        self.first_backlog_day: float | None = None
        self.units_demanded = 0
        self.units_lost = 0
        self.partial_orders = 0

    def record_demand(self, order: "Order") -> None:
        """Sipariş karşılanmadan önce talep edilen miktarı kaydeder."""
        self.units_demanded += int(order.quantity)

    def record_delivery(self, factory_id: int, order: "Order", delivered_at: float,
                        quantity: int | None = None) -> None:
        qty = int(order.quantity if quantity is None else quantity)
        on_time = (delivered_at - order.placed_at) <= self.lt_expected_max
        self.deliveries.append(
            DeliveryRecord(
                factory_id=factory_id,
                customer_id=order.customer_id,
                order_id=order.order_id,
                placed_at=order.placed_at,
                delivered_at=delivered_at,
                on_time=on_time,
                quantity=qty,
                full=(qty >= int(order.quantity)),
            )
        )

    def record_lost_sale(self, factory_id: int, order: "Order", units: int | None = None) -> None:
        """Kaybedilen miktar belirtilmezse siparişin tamamını kayıp sayar."""
        lost_units = int(order.quantity if units is None else units)
        self.units_lost += lost_units
        if lost_units >= int(order.quantity):
            self.lost_sales.append((factory_id, order.order_id))
        else:
            self.partial_orders += 1
        if self.first_backlog_day is None:
            self.first_backlog_day = order.placed_at

    @property
    def lost_penalty_count(self) -> int:
        """Ceza hesabında kurala göre kaybedilen sipariş veya birim sayısını kullanır."""
        return self.units_lost if self.lost_penalty_basis == "units" else len(self.lost_sales)

    @property
    def units_on_time(self) -> int:
        return sum(d.quantity for d in self.deliveries if d.on_time)

    @property
    def units_delivered(self) -> int:
        return sum(d.quantity for d in self.deliveries)

    @property
    def unit_fill_rate(self) -> float:
        """Zamanında teslim edilen birimlerin talep edilen birimlere oranını verir. Talep yoksa oran birdir."""
        return 1.0 if self.units_demanded == 0 else self.units_on_time / self.units_demanded

    def summary(self) -> dict:
        on_time_count = sum(1 for d in self.deliveries if d.on_time and d.full)
        late_count = sum(1 for d in self.deliveries if (not d.on_time) and d.full)
        lost_count = len(self.lost_sales)
        return {
            "demand_fulfillment": on_time_count,
            "late_deliveries": late_count,
            "lost_sales": lost_count,
            "partial_orders": self.partial_orders,
            "total_orders": on_time_count + late_count + lost_count + self.partial_orders,
            "first_backlog_day": self.first_backlog_day,
            "units_demanded": self.units_demanded,
            "units_on_time": self.units_on_time,
            "units_lost": self.units_lost,
            "unit_fill_rate": round(self.unit_fill_rate, 4),
        }
