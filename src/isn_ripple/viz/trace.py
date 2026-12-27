"""Simülasyon boyunca stokları, teslimatları, kararları ve maliyetleri kaydeder.
Günlük stok kayıtları ile karar adımlarındaki maliyetler ayrı tutulur."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

ACTION_NAMES = ("bekle", "paylaş", "artır", "ikame")
ACTION_NAMES_EN = ("wait", "share", "boost", "substitute")


def policy_noop(obs, env):
    """Tüm ajanlar için beklemeyi seçer."""
    return {a: 0 for a in env.agents}


def policy_always_substitute(obs, env):
    """Tüm ajanlar için koşulsuz ikameyi seçer."""
    return {a: 3 for a in env.agents}


def policy_always_share(obs, env):
    """Yalnızca firmalar arası paylaşımı seçer."""
    return {a: 1 for a in env.agents}


def policy_random(rng):
    """Karşılaştırma için rastgele eylemler seçer."""
    def fn(obs, env):
        return {a: int(rng.integers(0, 4)) for a in env.agents}
    return fn


def policy_from_actor(actor, device="cpu", greedy=True):
    """Eğitilmiş PyTorch modelinden bir karar işlevi oluşturur."""
    import torch

    def fn(obs, env):
        agents = list(env.agents)
        o = np.stack([obs[a] for a in agents], axis=0)
        with torch.no_grad():
            logits = actor.forward(torch.as_tensor(o, dtype=torch.float32, device=device))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            act = torch.argmax(logits, dim=-1) if greedy else \
                torch.distributions.Categorical(logits=logits).sample()
        fn.last_probs = probs
        return {a: int(act[i].item()) for i, a in enumerate(agents)}

    fn.last_probs = None
    return fn


POLICIES: dict[str, Callable | None] = {
    "b0_noop": policy_noop,
    "b1_kural": None,
    "b2_ikame": policy_always_substitute,
    "paylasim": policy_always_share,
}

POLICY_LABELS = {
    "b0_noop": "Müdahalesiz politika",
    "b1_kural": "Paylaşım öncelikli kural",
    "b2_ikame": "Koşulsuz ikame",
    "paylasim": "Yalnız paylaşım",
    "rastgele": "Rastgele politika",
    "checkpoint": "Eğitilmiş politika",
}


@dataclass
class SimTrace:
    """Bir replikasyonun stok, karar ve maliyet geçmişini tutar."""

    label: str
    policy: str
    seed: int
    n_firms: int
    horizon: int
    step_days: int
    disrupt_active: bool
    disrupt_start: float
    disrupt_end: float
    tta: int

    # Günlük dizilerde satırlar günleri, varsa sütunlar firmaları gösterir.
    days: np.ndarray
    m1: np.ndarray
    p: np.ndarray
    pending_collab: np.ndarray
    pending_supply: np.ndarray
    lost_cum: np.ndarray
    starved: np.ndarray
    disrupted: np.ndarray
    sub_remaining: np.ndarray
    ontime_cum: np.ndarray
    late_cum: np.ndarray
    sub_units_cum: np.ndarray

    daily_cost_hold: np.ndarray
    daily_cost_lost: np.ndarray
    daily_cost_sub: np.ndarray
    daily_cost_viab: np.ndarray

    decision_days: np.ndarray
    actions: np.ndarray
    action_effective: np.ndarray
    action_probs: np.ndarray | None
    obs: np.ndarray
    step_cost: np.ndarray

    supply_arrivals: list = field(default_factory=list)
    transfers: list = field(default_factory=list)
    lost_events: list = field(default_factory=list)
    deliveries: list = field(default_factory=list)

    meta: dict = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        """Ortamın karar adımlarında hesapladığı maliyetleri toplar."""
        return float(self.step_cost.sum())

    @property
    def demand_fulfillment(self) -> int:
        """İzin verilen süre içinde teslim edilen sipariş sayısını verir."""
        return int(self.ontime_cum[-1])

    @property
    def total_lost(self) -> int:
        return int(self.lost_cum[-1].sum())

    @property
    def substitute_units(self) -> float:
        return float(self.sub_units_cum[-1])

    @property
    def stress(self) -> np.ndarray:
        """Toplam stok sıfırken gerilim birdir. Stok hedefin iki katına ulaşana kadar gerilim doğrusal olarak azalır."""
        cap = max(1.0, float(self.meta.get("target_S", 4)))
        total = self.m1 + self.p
        return np.clip(1.0 - total / (2.0 * cap), 0.0, 1.0)

    def summary(self) -> dict:
        return {
            "etiket": self.label,
            "politika": self.policy,
            "tohum": self.seed,
            "DF": self.demand_fulfillment,
            "kayıp": self.total_lost,
            "maliyet": round(self.total_cost, 1),
            "ikame_birimi": round(self.substitute_units, 1),
            "paylaşım_olayı": int(self.meta.get("share_events", 0)),
            "ikame_olayı": int(self.meta.get("substitute_events", 0)),
            "stoksuz_firma_gun": int(self.starved.sum()),
        }

    def to_dataframe(self):
        """Gün ve firma başına bir satır içeren tablo oluşturur."""
        import pandas as pd
        rows = []
        for t, day in enumerate(self.days):
            for i in range(self.n_firms):
                rows.append({
                    "gun": float(day), "firma": f"F{i + 1}",
                    "M1": float(self.m1[t, i]), "P": float(self.p[t, i]),
                    "yoldaki_isbirligi": float(self.pending_collab[t, i]),
                    "yoldaki_tedarik": float(self.pending_supply[t, i]),
                    "kumulatif_kayip": float(self.lost_cum[t, i]),
                    "stoksuz": bool(self.starved[t, i]),
                    "gerilim": float(self.stress[t, i]),
                    "bozulma": bool(self.disrupted[t]),
                })
        return pd.DataFrame(rows)


def record_trace(
    config: dict,
    *,
    policy: str = "b1_kural",
    action_fn: Callable | None = None,
    seed: int = 42,
    disrupt_active: bool = True,
    info_sharing: str = "local",
    tta: int = 0,
    step_days: int | None = None,
    label: str | None = None,
) -> SimTrace:
    """Simülasyonu çalıştırır ve durum geçmişini kaydeder."""
    from ..rl.pettingzoo_env import IsnParallelEnv

    auto_b1 = (policy == "b1_kural" and action_fn is None)
    if action_fn is None and not auto_b1:
        if policy not in POLICIES or POLICIES[policy] is None:
            raise ValueError(
                f"Bilinmeyen politika '{policy}'. Seçenekler: {sorted(POLICIES)} "
                f"ya da doğrudan action_fn verin."
            )
        action_fn = POLICIES[policy]

    transfers: list[dict] = []
    supply_arrivals: list[dict] = []
    lost_events: list[dict] = []

    env = IsnParallelEnv(
        copy.deepcopy(config), disrupt_active=disrupt_active, info_sharing=info_sharing,
        step_days=step_days, seed=seed, collab_manual=not auto_b1, tta=tta,
    )
    if env.config.get("karsilama", {}).get("mode") == "partial":
        raise ValueError("Kısmi karşılama için günlük kayıt desteklenmiyor.")
    step_days = int(env.step_days)
    obs, _ = env.reset(seed=seed)
    agents = list(env.possible_agents)
    n = len(agents)
    horizon = int(env.horizon)

    _attach_hooks(env, transfers, supply_arrivals, lost_events)

    T = horizon
    m1 = np.zeros((T, n)); p = np.zeros((T, n))
    pend_c = np.zeros((T, n)); pend_s = np.zeros((T, n))
    lost_c = np.zeros((T, n)); starved = np.zeros((T, n), dtype=bool)
    disrupted = np.zeros(T, dtype=bool); sub_rem = np.zeros(T)
    ontime_c = np.zeros(T); late_c = np.zeros(T); subu_c = np.zeros(T)
    d_hold = np.zeros(T); d_lost = np.zeros(T); d_sub = np.zeros(T); d_viab = np.zeros(T)

    dec_days: list[float] = []
    acts: list[np.ndarray] = []
    acts_eff: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    obs_hist: list[np.ndarray] = []
    step_costs: list[float] = []

    cost = env.config["maliyet"]
    c_hold = float(cost["cost_holding_per_unit_day"])
    c_lost = float(cost["cost_lost_sale_per_unit"])
    c_sub = float(cost.get("cost_substitute_premium", 1.2))
    prev_lost_total = 0.0
    prev_sub_units = 0.0

    for day in range(horizon):
        if day % step_days == 0:
            if action_fn is not None:
                a_map = action_fn(obs, env)
                a_vec = np.array([int(a_map[a]) for a in agents], dtype=int)
                eff = np.zeros(n, dtype=bool)
                if env.network.supplier.is_disrupted:
                    for i, name in enumerate(agents):
                        eff[i] = _action_is_effective(env, i, a_vec[i])
                        env.network.collaboration.adapt_firm(i, ACTION_NAMES_EN[a_vec[i]])
                pr = getattr(action_fn, "last_probs", None)
                probs.append(np.asarray(pr, dtype=float) if pr is not None
                             else np.full((n, 4), np.nan))
            else:
                a_vec = np.full(n, -1, dtype=int)
                eff = np.zeros(n, dtype=bool)
                probs.append(np.full((n, 4), np.nan))
            dec_days.append(float(day))
            acts.append(a_vec)
            acts_eff.append(eff)
            obs_hist.append(np.stack([obs[a] for a in agents], axis=0))

        env.t = day + 1
        env.env.run(until=env.t)

        for i, f in enumerate(env.network.factories):
            m1[day, i] = f.m1_inventory
            p[day, i] = f.p_inventory
            pend_c[day, i] = f.pending_collab
            pend_s[day, i] = f.pending_m1_orders
            lost_c[day, i] = f.lost_orders
            starved[day, i] = (f.m1_inventory == 0 and f.p_inventory == 0)
        disrupted[day] = bool(env.network.supplier.is_disrupted)
        sub_rem[day] = float(env.network.collaboration.sub_remaining)
        ontime_c[day] = sum(1 for d in env.metrics.deliveries if d.on_time)
        late_c[day] = sum(1 for d in env.metrics.deliveries if not d.on_time)
        subu_c[day] = float(env.network.collaboration.substitute_units)

        # Günlük maliyetler grafik içindir. Toplam maliyet karar adımlarından hesaplanır.
        d_hold[day] = (m1[day].sum() + p[day].sum()) * c_hold
        d_lost[day] = (lost_c[day].sum() - prev_lost_total) * c_lost
        prev_lost_total = lost_c[day].sum()
        if env.sub_premium_on:
            d_sub[day] = (subu_c[day] - prev_sub_units) * c_sub
            prev_sub_units = subu_c[day]
        if env.viability_on:
            d_viab[day] = starved[day].sum() * env.viability_w

        if (day + 1) % step_days == 0 or (day + 1) == horizon:
            step_costs.append(float(env._period_cost()))
            obs = {a: env._obs(i) for i, a in enumerate(agents)}

    return SimTrace(
        label=label or POLICY_LABELS.get(policy, policy),
        policy=policy, seed=seed, n_firms=n, horizon=horizon, step_days=step_days,
        disrupt_active=disrupt_active,
        disrupt_start=float(env.disrupt_start),
        disrupt_end=float(env.disrupt_start
                          + env.config["disrupsiyon"]["disrupt_recovery_duration"]),
        tta=tta,
        days=np.arange(1, horizon + 1, dtype=float),
        m1=m1, p=p, pending_collab=pend_c, pending_supply=pend_s, lost_cum=lost_c,
        starved=starved, disrupted=disrupted, sub_remaining=sub_rem,
        ontime_cum=ontime_c, late_cum=late_c, sub_units_cum=subu_c,
        daily_cost_hold=d_hold, daily_cost_lost=d_lost,
        daily_cost_sub=d_sub, daily_cost_viab=d_viab,
        decision_days=np.array(dec_days), actions=np.array(acts),
        action_effective=np.array(acts_eff), action_probs=np.array(probs),
        obs=np.array(obs_hist), step_cost=np.array(step_costs),
        supply_arrivals=supply_arrivals, transfers=transfers, lost_events=lost_events,
        deliveries=[{"day": float(d.delivered_at), "firm": int(d.factory_id),
                     "on_time": bool(d.on_time)} for d in env.metrics.deliveries],
        meta={
            "share_events": env.network.collaboration.share_events,
            "substitute_events": env.network.collaboration.substitute_events,
            "target_S": env.config["envanter"]["target_inventory_S"],
            "reorder_s": env.config["envanter"]["reorder_point_s"],
            "sub_capacity": env.config.get("uretim", {}).get("substitute_capacity_per_period"),
            "stochasticity": env.config.get("stochasticity", "deterministic"),
            "info_sharing": info_sharing,
            "viability_w": env.viability_w if env.viability_on else 0.0,
            "obs_dim": int(env._obs_dim),
        },
    )


def _action_is_effective(env, firm_id, action) -> bool:
    """Stok konumuna ve seçilen eyleme göre transfer isteği başlatılıp başlatılamayacağını belirler."""
    f = env.network.factories[firm_id]
    if action in (0, 2):
        return False
    return (f.m1_inventory + f.pending_collab) <= f.s


def _attach_hooks(env, transfers, supply_arrivals, lost_events):
    """Transferleri kaydetmek için simülasyona bir dinleyici bağlar."""
    env.network.collaboration.on_transfer = transfers.append

    for f in env.network.factories:
        orig = f.receive_m1

        def wrapped(qty, _f=f, _orig=orig):
            supply_arrivals.append({"day": float(env.env.now), "to": int(_f.factory_id),
                                    "qty": float(qty)})
            return _orig(qty)

        f.receive_m1 = wrapped

    orig_lost = env.metrics.record_lost_sale

    def wrapped_lost(factory_id, order, units=None, _orig=orig_lost):
        lost_events.append({"day": float(env.env.now), "firm": int(factory_id),
                            "units": int(order.quantity if units is None else units)})
        return _orig(factory_id, order, units=units)

    env.metrics.record_lost_sale = wrapped_lost


def compare(config: dict, policies: list[str], *, seeds: list[int] | None = None,
            **kwargs) -> list[SimTrace]:
    """Politikaları aynı ayar ve tohumlarla çalıştırıp kayıtlarını döndürür."""
    seeds = seeds or [42]
    out = []
    for pol in policies:
        for sd in seeds:
            out.append(record_trace(config, policy=pol, seed=sd, **kwargs))
    return out


def summary_table(traces: list[SimTrace]):
    """Simülasyon kayıtlarını bir karşılaştırma tablosunda toplar."""
    import pandas as pd
    return pd.DataFrame([t.summary() for t in traces])


__all__ = [
    "SimTrace", "record_trace", "compare", "summary_table",
    "POLICIES", "POLICY_LABELS", "ACTION_NAMES", "ACTION_NAMES_EN",
    "policy_noop", "policy_always_substitute", "policy_always_share",
    "policy_random", "policy_from_actor",
]
