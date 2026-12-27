"""Tedarik kesintisi sırasında firmalar arasındaki paylaşımı ve ikameyi yönetir.
Otomatik kipte paylaşım öncelikli kural, elle yönetilen kipte ajanın kararı uygulanır.
Paylaşımda her firma yalnızca yeniden sipariş noktasını aşan ortak malzemeyi verebilir."""

from __future__ import annotations

from simpy.events import URGENT, Event

B1_ZAMAN_MODES = ("gun_sonu", "gun_basi")


class CollaborationController:
    """İş birliği isteklerini, yoldaki miktarları ve teslimatları izler."""

    def __init__(self, env, network, lt_factory_factory, disrupt_start_day, tta, manual=False,
                 sub_capacity=None, sub_reset_period=1, on_transfer=None, loop_days=1,
                 b1_timing="gun_sonu", window_start="sabit"):
        self.env = env
        self.on_transfer = on_transfer
        self.network = network
        self.lt_ff = lt_factory_factory
        self.disrupt_start_day = disrupt_start_day
        self.tta = tta
        self.share_events = 0
        self.substitute_events = 0
        self.substitute_units = 0
        self.manual = manual
        self.sub_capacity = sub_capacity
        self.sub_remaining = float("inf") if sub_capacity is None else float(sub_capacity)
        self.sub_reset_period = sub_reset_period
        self.loop_days = int(loop_days)
        if self.loop_days < 1:
            raise ValueError("loop_days >= 1 olmalı")
        if b1_timing not in B1_ZAMAN_MODES:
            raise ValueError(f"karar.b1_zaman {b1_timing!r} geçersiz. Geçerli değerler: {B1_ZAMAN_MODES}")
        self.b1_timing = b1_timing
        self.window_start = window_start
        self.in_transit: dict[int, list] = {}
        if sub_capacity is not None:
            self.env.process(self._budget_manager())
        if not manual:
            self.env.process(self._adaptation_loop())

    def _budget_manager(self):
        """Her talep döneminde ortak ikame kapasitesini yeniler."""
        while True:
            self.sub_remaining = float(self.sub_capacity)
            yield self.env.timeout(self.sub_reset_period)

    def _window_open(self):
        sup = self.network.supplier
        if not sup.is_disrupted:
            return False
        start = sup.disrupted_since if self.window_start == "gercek" else self.disrupt_start_day
        return self.env.now >= start + self.tta

    def _tick(self, delay):
        """Gün başı kararı seçildiğinde kararı aynı andaki olağan olaylardan önce işler."""
        if self.b1_timing == "gun_sonu":
            return self.env.timeout(delay)
        ev = Event(self.env)
        ev._ok = True
        ev._value = None
        self.env.schedule(ev, URGENT, delay)
        return ev

    def _adaptation_loop(self):
        """Stok konumu `s` eşiğini aşmayan firmalar için `S` düzeyine kadar ikmal ister."""
        while True:
            yield self._tick(self.loop_days)
            if not self._window_open():
                continue
            for f in self.network.factories:
                position = f.m1_inventory + f.pending_collab
                if position <= f.s:
                    need = f.S - position
                    f.pending_collab += need
                    self.env.process(self._fulfill(f.factory_id, need))

    def _track(self, factory_id, quantity):
        entry = [float(self.env.now) + float(self.lt_ff), int(quantity)]
        self.in_transit.setdefault(int(factory_id), []).append(entry)
        return entry

    def _untrack(self, factory_id, entry):
        lst = self.in_transit.get(int(factory_id), [])
        for k, e in enumerate(lst):
            if e is entry:
                del lst[k]
                return

    def _fulfill(self, factory_id, quantity):
        """Teslim anında önce paylaşılabilir malzemeyi kullanır ve kalan ihtiyaç için ikameye başvurur."""
        entry = self._track(factory_id, quantity)
        yield self.env.timeout(self.lt_ff)
        self._untrack(factory_id, entry)
        delivered_share = 0
        donors: dict[int, int] = {}
        for donor in self.network.factories:
            if donor.factory_id == factory_id:
                continue
            surplus = max(0, donor.shareable_m1() - donor.s)
            take = min(surplus, quantity - delivered_share)
            if take > 0:
                donor.give_shared(take)
                delivered_share += take
                donors[donor.factory_id] = take
            if delivered_share >= quantity:
                break
        if delivered_share > 0:
            self.share_events += 1
        substitute_qty = quantity - delivered_share
        actual_sub = min(substitute_qty, self.sub_remaining)
        if actual_sub > 0:
            self.sub_remaining -= actual_sub
            self.substitute_events += 1
            self.substitute_units += actual_sub
        f = self.network.factories[factory_id]
        f.m1_inventory += delivered_share
        f.receive_substitute(actual_sub)
        f.pending_collab -= quantity
        if delivered_share + actual_sub > 0:
            f.on_m1_inflow()
        self._emit(factory_id, quantity, donors, actual_sub, "b1_hierarchy")

    def adapt_firm(self, factory_id, mechanism):
        """Stok konumu eşiği aşmıyorsa ajanın seçtiği paylaşım veya ikame isteğini başlatır."""
        f = self.network.factories[factory_id]
        position = f.m1_inventory + f.pending_collab
        if position > f.s or mechanism in ("wait", "boost"):
            return
        need = f.S - position
        f.pending_collab += need
        self.env.process(self._fulfill_manual(factory_id, need, mechanism))

    def _fulfill_manual(self, factory_id, quantity, mechanism):
        entry = self._track(factory_id, quantity)
        yield self.env.timeout(self.lt_ff)
        self._untrack(factory_id, entry)
        delivered = 0
        donors: dict[int, int] = {}
        sub_qty = 0
        if mechanism == "share":
            for donor in self.network.factories:
                if donor.factory_id == factory_id:
                    continue
                take = min(max(0, donor.shareable_m1() - donor.s), quantity - delivered)
                donor.give_shared(take)
                delivered += take
                if take > 0:
                    donors[donor.factory_id] = take
                if delivered >= quantity:
                    break
            self.share_events += 1
        elif mechanism == "substitute":
            delivered = min(quantity, self.sub_remaining)
            if delivered > 0:
                self.sub_remaining -= delivered
                self.substitute_events += 1
                self.substitute_units += delivered
                sub_qty = delivered
        f = self.network.factories[factory_id]
        if mechanism == "substitute":
            f.receive_substitute(delivered)
        else:
            f.m1_inventory += delivered
        f.pending_collab -= quantity  # Kısmi teslimatta da isteğin tamamı kapanır.
        if delivered > 0:
            f.on_m1_inflow()
        self._emit(factory_id, quantity, donors, sub_qty, mechanism)

    def _emit(self, factory_id, requested, donors, substitute_qty, mechanism):
        """Dinleyici varsa teslimatın ayrıntılarını bildirir."""
        if self.on_transfer is None:
            return
        self.on_transfer({
            "day": float(self.env.now),
            "to": int(factory_id),
            "requested": float(requested),
            "share_from": {int(k): float(v) for k, v in donors.items()},
            "share_qty": float(sum(donors.values())),
            "substitute_qty": float(substitute_qty),
            "mechanism": mechanism,
        })
