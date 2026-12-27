"""Kısıtlı DP ile bekleme ve ikame eylemleri arasından seçim yapar.
Ajan yalnızca eylemi seçer. Stok konumu `s` eşiğini aşmıyorsa sipariş miktarı,
stok konumunu `S` düzeyine tamamlayacak kadardır. Stok konumuna iş birliği yoluyla gelecek birimler de girer."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

from ..simulation.env import _normalize_keys
from .dp_central import Physics, demand_pmf, physics_from_cfg

WAIT, SUBSTITUTE = 0, 1
_ENV_ACTION = {WAIT: 0, SUBSTITUTE: 3}


@dataclass
class RlSpec:
    ph: Physics
    s: int
    S: int
    tta: int = 0
    p_rule: str = "tek_birim"
    direct: str = "pencerede"
    uyum_herkese: bool = False

    def rl_can_act(self, t: int) -> bool:
        """Günün olayları işlenmeden önce ajanın karar verip veremeyeceğini belirler."""
        return (self.ph.disrupt and t % self.ph.step == 0
                and self.ph.d_start < t <= self.ph.d_start + self.ph.d_dur
                and (not self.uyum_herkese or t >= self.ph.d_start + self.tta))

    def window_open(self, t: int) -> bool:
        """Günün olayları işlenirken fabrikanın iş birliği yapıp yapamayacağını belirler."""
        return (self.ph.disrupt and self.ph.d_start <= t < self.ph.d_start + self.ph.d_dur
                and t >= self.ph.d_start + self.tta)


@dataclass
class DPRlResult:
    value: float
    total: float
    n_states: int
    n_states_max_day: int
    seconds: float
    pmf: dict[int, float]
    policy: dict = field(repr=False)
    spec: RlSpec = field(repr=False)


def rl_spec_from_cfg(cfg: dict, *, disrupt: bool = True, tta: Optional[int] = None,
                     viability_weight: Optional[float] = None) -> RlSpec:
    from ..topology.network import g9_options, model_options
    cfg = _normalize_keys(cfg)
    g9 = g9_options(cfg)
    tta = g9["uyum_suresi"] if tta is None else int(tta)
    ph = physics_from_cfg(cfg, disrupt=disrupt, viability_weight=viability_weight)
    opt = model_options(cfg)
    if opt["toparlanma_kontrolu"] and ph.disrupt and ph.d_start + ph.d_dur + ph.lt_sf < ph.T:
        raise NotImplementedError("Kısıtlı DP, toparlanma anında verilen (s,S) siparişinin ufuk içinde ulaşmasını "
                                  "modellemiyor. Toparlanma zamanı + lt_sf ≥ T olmalı.")
    return RlSpec(ph=ph, s=int(cfg["envanter"]["reorder_point_s"]),
                  S=int(cfg["envanter"]["target_inventory_S"]), tta=tta,
                  p_rule=opt["p_yenileme"], direct=opt["dogrudan_uretim"],
                  uyum_herkese=bool(g9["uyum_herkese"]))


def _day_events(spec: RlSpec, t: int, m1: int, p: int, sup: tuple, col: tuple, q: int):
    """Günün varışlarını ve siparişlerini işleyerek stokları, sevkiyatları, kayıpları ve maliyeti hesaplar."""
    ph = spec.ph
    if spec.p_rule == "hedefe_tamamla":
        return _day_events_tamamla(spec, t, m1, p, sup, col, q)
    cost = 0.0
    # Aynı gün önce iş birliği teslimatı, sonra müşteri siparişi, en son tedarik teslimatı işlenir.
    arr = col[0]
    m1 += arr
    cost += ph.g * arr
    col_next = list(col[1:])
    while len(col_next) < ph.lt_ff:
        col_next.append(0)
    sup_next = [sup[1], 0]
    shipped = 0

    def reorder(m1_now):
        if not spec.window_open(t):
            pos = m1_now + sup[1]
            if pos <= spec.s:
                qty = spec.S - pos
                t_arr = t + ph.lt_sf
                if t_arr < ph.T and not ph.in_disr(t_arr):
                    sup_next[1] += qty

    direct_ok = spec.direct == "her_zaman" or spec.window_open(t)
    if q > 0:
        if ph.rule == "all_or_nothing":
            if p >= q:
                p -= q
                shipped = q
                k = min(1 if spec.p_rule == "tek_birim" else q, m1)
                if k >= 1:
                    m1 -= k
                    p += k
                    reorder(m1)
            elif direct_ok and m1 >= q:
                m1 -= q
                shipped = q
                reorder(m1)
            else:
                cost += ph.p
        else:
            from_p = min(p, q)
            p -= from_p
            rem = q - from_p
            from_m1 = 0
            if rem > 0 and direct_ok:
                from_m1 = min(m1, rem)
                m1 -= from_m1
                rem -= from_m1
            shipped = q - rem
            if from_p > 0:
                k = min(1 if spec.p_rule == "tek_birim" else from_p, m1)
                if k >= 1:
                    m1 -= k
                    p += k
                    reorder(m1)
            elif from_m1 > 0:
                reorder(m1)
            cost += ph.p * rem
    m1 += sup[0]
    if ph.charged(t):
        cost += ph.h * ph.step * (m1 + p)
        if m1 == 0 and p == 0:
            cost += ph.lam * ph.step
    return m1, p, tuple(sup_next), tuple(col_next), cost, shipped


def _day_events_tamamla(spec: RlSpec, t: int, m1: int, p: int, sup: tuple, col: tuple, q: int):
    """Ürün stokunu hedefe tamamlama kuralıyla günün olaylarını işler."""
    ph = spec.ph
    hedef = ph.init
    cost = 0.0
    sup_next = [sup[1], 0]
    bugun = [0]

    def tamamla(m1_, p_):
        k = min(max(0, hedef - p_), m1_)
        return m1_ - k, p_ + k

    def reorder(m1_now, yolda):
        if spec.window_open(t):
            return
        pos = m1_now + yolda + bugun[0]
        if pos <= spec.s:
            qty = spec.S - pos
            bugun[0] += qty
            t_arr = t + ph.lt_sf
            if t_arr < ph.T and not ph.in_disr(t_arr):
                sup_next[1] += qty

    arr = col[0]
    m1 += arr
    cost += ph.g * arr
    col_next = list(col[1:])
    while len(col_next) < ph.lt_ff:
        col_next.append(0)
    if arr > 0:
        m1, p = tamamla(m1, p)
        reorder(m1, sup[0] + sup[1])
    shipped = 0
    direct_ok = spec.direct == "her_zaman" or spec.window_open(t)
    if q > 0:
        if ph.rule == "all_or_nothing":
            if p >= q:
                p -= q
                shipped = q
            elif direct_ok and m1 >= q:
                m1 -= q
                shipped = q
            else:
                cost += ph.p
        else:
            from_p = min(p, q)
            p -= from_p
            rem = q - from_p
            if rem > 0 and direct_ok:
                from_m1 = min(m1, rem)
                m1 -= from_m1
                rem -= from_m1
            shipped = q - rem
            cost += ph.p * rem
        if shipped > 0:
            m1, p = tamamla(m1, p)
            reorder(m1, sup[0] + sup[1])
    if sup[0] > 0:
        m1 += sup[0]
        m1, p = tamamla(m1, p)
        reorder(m1, sup[1])
    if ph.charged(t):
        cost += ph.h * ph.step * (m1 + p)
        if m1 == 0 and p == 0:
            cost += ph.lam * ph.step
    return m1, p, tuple(sup_next), tuple(col_next), cost, shipped


def _apply_action(spec: RlSpec, t: int, m1: int, col: tuple, a: int) -> tuple:
    """Seçilen eyleme göre yoldaki iş birliği miktarlarını günceller."""
    ph = spec.ph
    ext = list(col) + [0]
    if a == SUBSTITUTE and spec.rl_can_act(t):
        pos = m1 + sum(col)
        if pos <= spec.s and t + ph.lt_ff < ph.T:
            ext[ph.lt_ff] += spec.S - pos
    return tuple(ext)


def solve_dp_rl_space(cfg: dict, *, disrupt: bool = True, tta: Optional[int] = None,
                      viability_weight: Optional[float] = None,
                      pmf: Optional[dict[int, float]] = None) -> DPRlResult:
    """Her firma için beklenen maliyeti en aza indiren bekleme ve ikame kararlarını hesaplar."""
    spec = rl_spec_from_cfg(cfg, disrupt=disrupt, tta=tta, viability_weight=viability_weight)
    ph = spec.ph
    pmf = demand_pmf(cfg) if pmf is None else dict(pmf)
    pmf_items = sorted(pmf.items())
    order_set = set(ph.order_days)
    T = ph.T
    memo: dict[tuple, float] = {}
    policy: dict[tuple, int] = {}
    per_day: dict[int, int] = {}
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    def V(t, m1, p, sup, col):
        if t >= T:
            return 0.0
        key = (t, m1, p, sup, col)
        if key in memo:
            return memo[key]
        per_day[t] = per_day.get(t, 0) + 1
        actions = (WAIT, SUBSTITUTE) if spec.rl_can_act(t) else (WAIT,)
        best, best_a = math.inf, WAIT
        for a in actions:
            ext = _apply_action(spec, t, m1, col, a)
            if a == SUBSTITUTE and ext == tuple(col) + (0,):
                continue
            exp = 0.0
            if t in order_set:
                for q, pr in pmf_items:
                    m1n, pn, supn, coln, c, _ = _day_events(spec, t, m1, p, sup, ext, q)
                    exp += pr * (c + V(t + 1, m1n, pn, supn, coln))
            else:
                m1n, pn, supn, coln, c, _ = _day_events(spec, t, m1, p, sup, ext, 0)
                exp += c + V(t + 1, m1n, pn, supn, coln)
            if exp < best - 1e-12:
                best, best_a = exp, a
        memo[key] = best
        policy[key] = best_a
        return best

    t0 = time.perf_counter()
    value = V(0, ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff))
    secs = time.perf_counter() - t0
    return DPRlResult(value=round(value, 4), total=round(ph.n_firms * value, 4),
                      n_states=len(memo), n_states_max_day=max(per_day.values()),
                      seconds=secs, pmf=pmf, policy=policy, spec=spec)


def simulate_rl_policy(res: DPRlResult, demand: dict[tuple[int, int], int],
                       fixed_action: Optional[int] = None) -> dict:
    """Verilen talep dizisinde politikayı veya sabit bir eylemi uygular."""
    spec, ph = res.spec, res.spec.ph
    order_set = set(ph.order_days)
    total, sub_units, df, lost = 0.0, 0, 0, 0
    for i in range(ph.n_firms):
        m1, p, sup, col = ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)
        for t in range(ph.T):
            a = fixed_action if fixed_action is not None else res.policy.get((t, m1, p, sup, col), WAIT)
            ext = _apply_action(spec, t, m1, col, a)
            sub_units += ext[0]
            q = int(demand.get((i, t), 0)) if t in order_set else 0
            m1, p, sup, col, c, shipped = _day_events(spec, t, m1, p, sup, ext, q)
            total += c
            if q > 0:
                if shipped >= q and t + ph.lt_fc < ph.T:
                    df += 1
                if shipped == 0:
                    lost += 1
    return {"total_cost": round(total, 1), "df": df, "lost_orders": lost, "substitute_units": sub_units}


def drive_env(res: DPRlResult, cfg: dict, *, seed: int = 0, fixed_action: Optional[int] = None,
              check_state: bool = True) -> dict:
    """Kısıtlı DP politikasını çok ajanlı simülasyonda uygular."""
    from ..rl.pettingzoo_env import IsnParallelEnv
    spec, ph = res.spec, res.spec.ph
    cfg = _normalize_keys(cfg)
    env = IsnParallelEnv(cfg, seed=seed, collab_manual=True, disrupt_active=ph.disrupt, tta=spec.tta)
    env.reset(seed=seed)
    n = ph.n_firms
    st = [[ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)] for _ in range(n)]
    cost, done, info, mism = 0.0, False, {}, []
    order_set = set(ph.order_days)
    while not done:
        t = env.t
        acts = {}
        for i, ag in enumerate(env.agents):
            m1, p, sup, col = st[i]
            a = fixed_action if fixed_action is not None else res.policy.get((t, m1, p, sup, col), WAIT)
            acts[ag] = env.code_for("substitute" if a == SUBSTITUTE else "wait")
            st[i][3] = _apply_action(spec, t, m1, col, a)
        seen = {}
        m = env.metrics
        orig = m.record_demand

        def rec(order, _seen=seen, _orig=orig):
            _seen[(order.customer_id, int(order.placed_at))] = int(order.quantity)
            _orig(order)
        m.record_demand = rec
        _, rew, _, _, info = env.step(acts)
        m.record_demand = orig
        cost += -next(iter(rew.values()))
        for i in range(n):
            m1, p, sup, col = st[i]
            for d in range(t, env.t):
                if d > t:
                    col = tuple(col) + (0,)
                q = seen.get((i, d), 0) if d in order_set else 0
                m1, p, sup, col, _, _ = _day_events(spec, d, m1, p, sup, col, q)
            st[i] = [m1, p, sup, col]
            f = env.network.factories[i]
            if check_state and (f.m1_inventory, f.p_inventory) != (m1, p):
                mism.append((t, i, (f.m1_inventory, f.p_inventory), (m1, p)))
        done = not env.agents
    return {"total_cost": round(cost, 1), "df": next(iter(info.values()))["demand_fulfillment"],
            "substitute_units": env.network.collaboration.substitute_units,
            "lost_orders": len(env.metrics.lost_sales), "state_mismatches": mism}


__all__ = ["solve_dp_rl_space", "simulate_rl_policy", "drive_env", "rl_spec_from_cfg",
           "DPRlResult", "RlSpec", "WAIT", "SUBSTITUTE"]
