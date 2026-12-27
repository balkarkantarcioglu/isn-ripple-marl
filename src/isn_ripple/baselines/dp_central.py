"""Merkezi karar problemini her firma için geriye doğru dinamik programlamayla çözer.
Kararlar yalnız o ana kadar edinilen bilgiye dayanır. Sipariş miktarını politika belirler.
Firmalar ortak bir ikame kapasitesiyle sınırlıysa `dp_joint.py` kullanılır."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

from ..simulation.env import _normalize_keys, decision_settings
from ..simulation.stochasticity import build_stoch_model
from ..topology.network import fulfillment_mode
from .b3_oracle_env import order_days

POISSON_SUPPORT = 12


def demand_pmf(cfg: dict) -> dict[int, float]:
    """Her sipariş miktarının olasılığını verir. Model sabit teslim süreleri gerektirir."""
    cfg = _normalize_keys(cfg)
    stoch = build_stoch_model(cfg, 0)
    unit = int(cfg["talep"].get("demand_unit", 1))
    if stoch.mode == "deterministic":
        return {unit: 1.0}
    if stoch.mode == "full":
        raise ValueError("stochasticity='full' için DP tanımsız: teslim süreleri rastgele.")
    if stoch.demand_dist == "empirical":
        return {int(v): float(p) for v, p in zip(stoch.pmf_values, stoch.pmf_probs)}
    lam = float(stoch.mean_order_size)
    pmf = {k: math.exp(-lam) * lam ** k / math.factorial(k) for k in range(POISSON_SUPPORT)}
    tail = 1.0 - sum(pmf.values())
    pmf[POISSON_SUPPORT - 1] += tail  # Kesme noktasının ötesindeki olasılık son miktara eklenir.
    return pmf


@dataclass
class Physics:
    """Stok hareketlerini, teslim sürelerini ve maliyetleri belirleyen parametreleri tutar."""
    T: int
    lt_sf: int
    lt_ff: int
    lt_fc: int
    init: int
    d_start: int
    d_dur: int
    h: float
    p: float
    g: float
    lam: float
    step: int
    rule: str
    n_firms: int
    order_days: list[int]
    disrupt: bool = True
    # İlk ikame kararına kadar geçen süre kesintinin başlangıcından itibaren gün cinsinden ölçülür.
    window_delay: int = 0
    # Siparişten sonra gelen malzeme o günün talebini karşılayamaz, ama gün sonu stokuna girer.
    varis_siparisten_sonra: bool = False

    @property
    def L(self) -> int:
        return max(self.lt_sf, self.lt_ff)

    @property
    def pipe_len(self) -> int:
        """Olay sırasına göre yoldaki miktarları izlemek için gereken zaman çizelgesinin uzunluğunu verir."""
        return 2 * self.L if self.varis_siparisten_sonra else self.L

    def advance(self, pipe: tuple, qs: int, qc: int) -> tuple[int, int, tuple]:
        """Yeni kararı sevkiyat takvimine ekler ve varışları siparişten önce ve sonra olmak üzere ayırır."""
        L = self.L
        if not self.varis_siparisten_sonra:
            ext = list(pipe) + [0]
            ext[self.lt_sf] += qs
            ext[self.lt_ff] += qc
            return ext[0], 0, tuple(ext[1:])
        es = list(pipe[:L]) + [0]
        ec = list(pipe[L:]) + [0]
        es[self.lt_sf] += qs
        ec[self.lt_ff] += qc
        return ec[0], es[0], tuple(es[1:]) + tuple(ec[1:])

    def in_disr(self, x: int) -> bool:
        return self.disrupt and self.d_start <= x < self.d_start + self.d_dur

    def sup_ok(self, t_arr: int) -> bool:
        return (t_arr >= self.lt_sf and t_arr < self.T and not self.in_disr(t_arr)
                and not self.in_disr(t_arr - self.lt_sf))

    def window(self, b: int) -> bool:
        return self.disrupt and self.d_start + self.window_delay <= b <= self.d_start + self.d_dur

    def charged(self, t: int) -> bool:
        """Gün sonu stokunun maliyet hesabına girip girmediğini belirler."""
        return (t + 1) % self.step == 0 or t + 1 == self.T


def physics_from_cfg(cfg: dict, *, disrupt: bool = True,
                     viability_weight: Optional[float] = None, window_delay: int = 0,
                     varis_siparisten_sonra: bool = False) -> Physics:
    cfg = _normalize_keys(cfg)
    od = cfg.get("odul", {}) or {}
    lam = float(od.get("viability_weight", 0.0)) if bool(od.get("viability_enabled", False)) else 0.0
    if viability_weight is not None:
        lam = float(viability_weight)
    g = float(cfg["maliyet"].get("cost_substitute_premium", 1.2))
    if not bool(od.get("substitute_premium_enabled", True)):
        g = 0.0
    return Physics(
        T=int(cfg["simulasyon"]["sim_horizon_days"]),
        lt_sf=int(cfg["lead_time"]["lt_supplier_factory"]),
        lt_ff=int(cfg["lead_time"]["lt_factory_factory"]),
        lt_fc=int(cfg["lead_time"]["lt_factory_customer"]),
        init=int(cfg["envanter"]["initial_stock"]),
        d_start=int(cfg["disrupsiyon"]["disrupt_start_day"]),
        d_dur=int(cfg["disrupsiyon"]["disrupt_recovery_duration"]),
        h=float(cfg["maliyet"]["cost_holding_per_unit_day"]),
        p=float(cfg["maliyet"]["cost_lost_sale_per_unit"]),
        g=g, lam=lam,
        step=decision_settings(cfg)["step_days"],
        rule=fulfillment_mode(cfg),
        n_firms=int(cfg["topoloji"]["n_firms"]),
        order_days=order_days(cfg),
        disrupt=disrupt,
        window_delay=int(window_delay),
        varis_siparisten_sonra=bool(varis_siparisten_sonra),
    )


@dataclass
class DPResult:
    value: float
    total: float
    n_states: int
    n_states_max_day: int
    seconds: float
    cap_inv: int
    cap_order: int
    ship_rule: str
    pmf: dict[int, float]
    policy: dict = field(repr=False)
    physics: Physics = field(repr=False)


def _day_transition(ph: Physics, t: int, I: int, q_demand: int, ship: bool, late: int = 0):
    """Talebi işler ve gün sonunda kalan stok ile maliyeti hesaplar."""
    cost = 0.0
    if q_demand > 0:
        if ph.rule == "all_or_nothing":
            if ship and I >= q_demand:
                I -= q_demand
            else:
                cost += ph.p
        else:
            s = min(I, q_demand) if ship else 0
            I -= s
            cost += ph.p * (q_demand - s)
    I += late
    if ph.charged(t):
        cost += ph.h * ph.step * I
        if I == 0:
            cost += ph.lam * ph.step
    return I, cost


def _core(ph: Physics, pmf: dict[int, float], cap_inv: int, cap_order: int, ship_rule: str,
          t0: int, I0: int, pipe0: tuple, t_end: Optional[int] = None, terminal=None):
    """Başlangıç durumundan erişilen durumların değerlerini hesaplar ve yeniden kullanmak üzere saklar."""
    pmf_items = sorted(pmf.items())
    order_set = set(ph.order_days)
    T = ph.T if t_end is None else int(t_end)
    memo: dict[tuple, float] = {}
    policy: dict[tuple, tuple] = {}
    per_day: dict[int, int] = {}
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    def V(t: int, I: int, pipe: tuple) -> float:
        if t >= T:
            if terminal is None:
                return 0.0
            if any(pipe):
                raise ValueError(f"t_end={T} gününde yolda sipariş var: {pipe}")
            return float(terminal[I])
        key = (t, I, pipe)
        if key in memo:
            return memo[key]
        per_day[t] = per_day.get(t, 0) + 1
        pos = I + sum(pipe)
        sup_opts = range(cap_order + 1) if ph.sup_ok(t + ph.lt_sf) else (0,)
        col_opts = range(cap_order + 1) if (ph.window(t) and t + ph.lt_ff < T) else (0,)
        ship_opts = (True, False) if (ship_rule == "free" and t in order_set) else (True,)
        best, best_a = math.inf, None
        for qs in sup_opts:
            for qc in col_opts:
                if pos + qs + qc > cap_inv and (qs or qc):
                    continue
                early, late, nxt = ph.advance(pipe, qs, qc)
                I1 = I + early
                for shp in ship_opts:
                    exp = ph.g * qc
                    if t in order_set:
                        for q, pr in pmf_items:
                            I2, c = _day_transition(ph, t, I1, q, shp, late)
                            exp += pr * (c + V(t + 1, I2, nxt))
                    else:
                        I2, c = _day_transition(ph, t, I1, 0, True, late)
                        exp += c + V(t + 1, I2, nxt)
                    if exp < best - 1e-12:
                        best, best_a = exp, (qs, qc, shp)
        memo[key] = best
        policy[key] = best_a
        return best

    value = V(t0, I0, pipe0)
    return value, memo, policy, per_day


def solve_dp_central(cfg: dict, *, disrupt: bool = True, cap_inv: int = 10, cap_order: int = 4,
                     ship_rule: str = "auto", viability_weight: Optional[float] = None,
                     pmf: Optional[dict[int, float]] = None, window_delay: int = 0,
                     varis_siparisten_sonra: bool = False) -> DPResult:
    """Özdeş firmaların toplam beklenen maliyetini tek firmanın çözümünden hesaplar."""
    if ship_rule not in ("auto", "free"):
        raise ValueError("ship_rule 'auto' ya da 'free' olmalı")
    ph = physics_from_cfg(cfg, disrupt=disrupt, viability_weight=viability_weight, window_delay=window_delay,
                          varis_siparisten_sonra=varis_siparisten_sonra)
    pmf = demand_pmf(cfg) if pmf is None else dict(pmf)
    t0 = time.perf_counter()
    value, memo, policy, per_day = _core(ph, pmf, cap_inv, cap_order, ship_rule,
                                         0, 2 * ph.init, tuple([0] * ph.pipe_len))
    secs = time.perf_counter() - t0
    return DPResult(value=round(value, 4), total=round(ph.n_firms * value, 4), n_states=len(memo),
                    n_states_max_day=max(per_day.values()), seconds=secs, cap_inv=cap_inv,
                    cap_order=cap_order, ship_rule=ship_rule, pmf=pmf, policy=policy, physics=ph)


def simulate_policy(res: DPResult, demand: dict[tuple[int, int], int]) -> dict:
    """Politikayı verilen talep dizisiyle uygular."""
    ph = res.physics
    T, L = ph.T, ph.L
    order_set = set(ph.order_days)
    flows = {"sup": {}, "prod": {}, "ship": {}, "su": {}, "sh": {}}
    tot = dict(hold=0.0, lost=0.0, sub=0.0, via=0.0, sub_units=0, df=0, lost_orders=0,
               lost_units=0, units_demanded=0, units_on_time=0)
    lt_fc = ph.lt_fc
    for i in range(ph.n_firms):
        I, pipe = 2 * ph.init, tuple([0] * ph.pipe_len)
        ip = ph.init
        for t in range(T):
            key = (t, I, pipe)
            if key not in res.policy:
                _, _, pol, _ = _core(ph, res.pmf, res.cap_inv, res.cap_order, res.ship_rule,
                                     t, I, pipe)
                for k, v in pol.items():
                    res.policy.setdefault(k, v)
            qs, qc, shp = res.policy[key]
            early, late, pipe = ph.advance(pipe, qs, qc)
            if qs:
                flows["sup"][(i, t + ph.lt_sf)] = qs
            if qc:
                flows["su"][(i, t + ph.lt_ff)] = qc
                tot["sub"] += ph.g * qc
                tot["sub_units"] += qc
            I1 = I + early
            q = int(demand.get((i, t), 0)) if t in order_set else 0
            I2, c = _day_transition(ph, t, I1, q, shp, late)
            shipped = I1 + late - I2
            if q > 0:
                tot["units_demanded"] += q
                flows["ship"][(i, t)] = shipped
                pr = max(0, shipped - ip)
                if pr:
                    flows["prod"][(i, t)] = pr
                ip = ip + pr - shipped
                if ph.rule == "all_or_nothing":
                    if shipped == 0:
                        tot["lost"] += ph.p
                        tot["lost_orders"] += 1
                        tot["lost_units"] += q
                else:
                    tot["lost"] += ph.p * (q - shipped)
                    tot["lost_units"] += q - shipped
                    if shipped == 0:
                        tot["lost_orders"] += 1
                if t + lt_fc < T:
                    tot["units_on_time"] += shipped
                    if shipped >= q:
                        tot["df"] += 1
            if ph.charged(t):
                tot["hold"] += ph.h * ph.step * I2
                if I2 == 0:
                    tot["via"] += ph.lam * ph.step
            I = I2
    total = tot["hold"] + tot["lost"] + tot["sub"] + tot["via"]
    return {
        "total_cost": round(total, 1), "holding_cost": round(tot["hold"], 1),
        "lost_cost": round(tot["lost"], 1), "sub_cost": round(tot["sub"], 1),
        "viability_cost": round(tot["via"], 1), "substitute_units": tot["sub_units"],
        "df": tot["df"], "lost_orders": tot["lost_orders"], "lost_units": tot["lost_units"],
        "unit_fill_rate": round(tot["units_on_time"] / tot["units_demanded"], 4)
        if tot["units_demanded"] else 1.0,
        "flows": flows,
    }


def expected_breakdown(res: DPResult) -> dict:
    """Durum olasılıklarını ileriye doğru hesaplayarak beklenen maliyeti kalemlerine ayırır."""
    ph = res.physics
    order_set = set(ph.order_days)
    pmf_items = sorted(res.pmf.items())
    acc = dict(hold=0.0, lost=0.0, sub=0.0, via=0.0, lost_orders=0.0, sub_units=0.0,
               sup_units=0.0, shipped=0.0, stock_sum=0.0)
    dist = {(2 * ph.init, tuple([0] * ph.pipe_len)): 1.0}
    for t in range(ph.T):
        nd: dict = {}
        for (I, pipe), w in dist.items():
            qs, qc, shp = res.policy[(t, I, pipe)]
            early, late, nxt = ph.advance(pipe, qs, qc)
            acc["sub"] += w * ph.g * qc
            acc["sub_units"] += w * qc
            acc["sup_units"] += w * qs
            I1 = I + early
            for q, pr in (pmf_items if t in order_set else [(0, 1.0)]):
                I2 = I1
                lost = 0.0
                if q > 0:
                    if ph.rule == "all_or_nothing":
                        if shp and I2 >= q:
                            I2 -= q
                        else:
                            lost = ph.p
                            acc["lost_orders"] += w * pr
                    else:
                        sh = min(I2, q) if shp else 0
                        I2 -= sh
                        lost = ph.p * (q - sh)
                        if sh == 0:
                            acc["lost_orders"] += w * pr
                acc["shipped"] += w * pr * (I1 - I2)
                acc["lost"] += w * pr * lost
                I2 += late
                if ph.charged(t):
                    acc["hold"] += w * pr * ph.h * ph.step * I2
                    acc["stock_sum"] += w * pr * I2
                    if I2 == 0:
                        acc["via"] += w * pr * ph.lam * ph.step
                k = (I2, nxt)
                nd[k] = nd.get(k, 0.0) + w * pr
        dist = nd
    n = ph.n_firms
    out = {k: round(n * v, 4) for k, v in acc.items() if k != "stock_sum"}
    out["toplam"] = round(n * (acc["hold"] + acc["lost"] + acc["sub"] + acc["via"]), 4)
    return out


def state_space_report(cfg: dict, *, n_firms_list=(1, 2, 3, 4, 5), lt_ff_list=(4, 6, 8),
                       cap_inv: int = 10, cap_order: int = 4, coupled_extra_per_slot: int = 3) -> list[dict]:
    """Durum sayısını ve çözüm süresini ölçer."""
    cfg = _normalize_keys(cfg)
    out = []
    for lt in lt_ff_list:
        c2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        c2["lead_time"] = dict(cfg["lead_time"], lt_factory_factory=lt)
        r = solve_dp_central(c2, cap_inv=cap_inv, cap_order=cap_order)
        per_firm_max = r.n_states_max_day
        for n in n_firms_list:
            coupled = (per_firm_max * coupled_extra_per_slot ** lt) ** n
            out.append({"lt_ff": lt, "n_firms": n, "per_firm_states_total": r.n_states,
                        "per_firm_states_max_day": per_firm_max, "per_firm_seconds": round(r.seconds, 2),
                        "decoupled_states_total": r.n_states * n,
                        "coupled_joint_states_per_day": coupled,
                        "coupled_feasible_1e8": coupled <= 1e8})
    return out


__all__ = ["solve_dp_central", "simulate_policy", "expected_breakdown", "demand_pmf", "physics_from_cfg",
           "state_space_report", "DPResult", "Physics"]
