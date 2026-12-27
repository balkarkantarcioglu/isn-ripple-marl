"""Geleceği bilen planlayıcının maliyetini simülasyondaki karar aralıklarına göre hesaplar.
Her karar anında, o günün olaylarından önceki stok esas alınır.
İkame primi varışta ödenir. Paylaşılan malzeme o ana kadar veren firmanın stokunda kalır.
Kayıp cezası, karşılama kuralına göre sipariş veya birim başına hesaplanır."""

from __future__ import annotations

from typing import Optional

import pulp

from ..simulation.env import _normalize_keys, decision_settings
from ..simulation.stochasticity import build_stoch_model
from ..topology.network import fulfillment_mode
from .cozucu import cbc_cozucu

SCENARIOS: list[tuple[str, str, dict]] = [
    ("bozulmasiz_serbest", "Kesinti yok",
     dict(disrupt=False, constrained=False)),
    ("bozulmali_serbest_min", "Kesinti var, serbest",
     dict(disrupt=True, constrained=False)),
    ("bozulmali_serbest_tamservis", "Kesinti var, tam hizmet",
     dict(disrupt=True, constrained=False, force_full=True)),
    ("bozulmali_kisitli_tamservis", "Kesinti var, kısıtlı ve tam hizmet",
     dict(disrupt=True, constrained=True, force_full=True)),
]


def order_days(cfg: dict) -> list[int]:
    """İlk talep döneminin sonundan simülasyon ufkuna kadar sipariş günlerini belirler."""
    cfg = _normalize_keys(cfg)
    T = int(cfg["simulasyon"]["sim_horizon_days"])
    period = int(cfg["talep"]["demand_period_days"])
    return list(range(period, T, period))


def demand_stream(cfg: dict, seed: Optional[int] = None) -> dict[tuple[int, int], int]:
    """Verilen tohumla her firmanın sipariş miktarını günlere göre üretir."""
    cfg = _normalize_keys(cfg)
    stoch = build_stoch_model(cfg, seed)
    if stoch.mode == "full":
        raise ValueError(
            "Geleceği bilen planlayıcı stochasticity='full' iken kullanılamaz. Teslim süreleri siparişlerin verildiği "
            "sırayla üretildiği için aynı tohum her politikada farklı bir gerçekleşme verebilir."
        )
    n_markets = int(cfg["topoloji"]["n_markets"])
    unit = int(cfg["talep"].get("demand_unit", 1))
    out: dict[tuple[int, int], int] = {}
    for t in order_days(cfg):
        for i in range(n_markets):
            out[(i, t)] = int(stoch.order_quantity(unit))
    return out


def build_env_oracle(cfg: dict, *, seed: Optional[int] = None, demand=None,
                     disrupt: bool = True, constrained: bool = False,
                     force_full: bool = False, no_collab: bool = False,
                     viability_weight: Optional[float] = None, fix_flows: Optional[dict] = None,
                     msg: bool = False, budget: Optional[int] = None,
                     ship_rule: str = "free") -> dict:
    """Planlama modelini çözer ve maliyeti kalemlerine ayırır."""
    cfg = _normalize_keys(cfg)
    F = list(range(int(cfg["topoloji"]["n_firms"])))
    T = int(cfg["simulasyon"]["sim_horizon_days"])
    lt_fc = int(cfg["lead_time"]["lt_factory_customer"])
    lt_sf = int(cfg["lead_time"]["lt_supplier_factory"])
    lt_ff = int(cfg["lead_time"]["lt_factory_factory"])
    init0 = int(cfg["envanter"]["initial_stock"])
    d_start = int(cfg["disrupsiyon"]["disrupt_start_day"])
    d_dur = int(cfg["disrupsiyon"]["disrupt_recovery_duration"])
    h = float(cfg["maliyet"]["cost_holding_per_unit_day"])
    p = float(cfg["maliyet"]["cost_lost_sale_per_unit"])
    g = float(cfg["maliyet"].get("cost_substitute_premium", 1.2))
    od = cfg.get("odul", {}) or {}
    sub_premium_on = bool(od.get("substitute_premium_enabled", True))
    lam = float(od.get("viability_weight", 0.0)) if bool(od.get("viability_enabled", False)) else 0.0
    if viability_weight is not None:
        lam = float(viability_weight)
    step = decision_settings(cfg)["step_days"]
    rule = fulfillment_mode(cfg)

    if demand is None:
        demand = demand_stream(cfg, seed)
    orders = {k: int(q) for k, q in demand.items() if int(q) > 0}
    days = range(T)

    boundaries = list(range(step, T, step)) + [T]

    def in_disr(x):
        return disrupt and d_start <= x < d_start + d_dur

    def sup_ok(t):             # Tedarikçinin hem sipariş hem de varış gününde çalışması gerekir.
        return t >= lt_sf and not in_disr(t) and not in_disr(t - lt_sf)

    def window_free(b):
        return disrupt and d_start <= b <= d_start + d_dur

    def window_rl(b):
        return disrupt and b % step == 0 and d_start < b <= d_start + d_dur

    decision_ok = window_rl if constrained else window_free
    arrivals = [a for a in days if a - lt_ff >= 0 and decision_ok(a - lt_ff)]
    if no_collab:
        arrivals = []
    A = set(arrivals)
    pairs = [(i, j) for i in F for j in F if i != j]

    m = pulp.LpProblem("isn_oracle_env", pulp.LpMinimize)
    I = "Integer"
    im = pulp.LpVariable.dicts("IM", (F, days), lowBound=0, cat=I)
    ip = pulp.LpVariable.dicts("IP", (F, days), lowBound=0, cat=I)
    sup = pulp.LpVariable.dicts("sup", (F, days), lowBound=0, cat=I)
    prod = pulp.LpVariable.dicts("prod", (F, days), lowBound=0, cat=I)
    sh = {(i, j, a): pulp.LpVariable(f"sh_{i}_{j}_{a}", lowBound=0, cat=I)
          for (i, j) in pairs for a in arrivals}
    su = {(j, a): pulp.LpVariable(f"su_{j}_{a}", lowBound=0, cat=I) for j in F for a in arrivals}
    ship: dict[tuple[int, int], pulp.LpVariable] = {}
    z: dict[tuple[int, int], pulp.LpVariable] = {}
    for (i, t), q in orders.items():
        if rule == "all_or_nothing":
            z[(i, t)] = pulp.LpVariable(f"z_{i}_{t}", cat="Binary")
            ship[(i, t)] = q * z[(i, t)]
            if force_full:
                m += z[(i, t)] == 1
        else:
            ship[(i, t)] = pulp.LpVariable(f"ship_{i}_{t}", lowBound=0, upBound=q, cat=I)
            if force_full:
                m += ship[(i, t)] == q

    if ship_rule not in ("free", "auto"):
        raise ValueError("ship_rule 'free' ya da 'auto' olmalı")
    if ship_rule == "auto" and rule != "all_or_nothing":
        raise NotImplementedError("ship_rule='auto' yalnızca “ya hep ya hiç” kuralında tanımlı")
    for i in F:
        for t in days:
            imp = im[i][t - 1] if t > 0 else init0
            ipp = ip[i][t - 1] if t > 0 else init0
            in_sh = pulp.lpSum(sh[(k, i, t)] for k in F if k != i) if t in A else 0
            out_sh = pulp.lpSum(sh[(i, k, t)] for k in F if k != i) if t in A else 0
            in_su = su[(i, t)] if t in A else 0
            m += im[i][t] == imp + sup[i][t] + in_sh + in_su - prod[i][t] - out_sh
            m += ip[i][t] == ipp + prod[i][t] - ship.get((i, t), 0)
            if not sup_ok(t):
                m += sup[i][t] == 0
            if ship_rule == "auto" and (i, t) in orders:
                q = orders[(i, t)]
                m += imp + ipp + sup[i][t] + in_sh + in_su <= q - 1 + 10_000 * z[(i, t)]

    if constrained:
        mbig = 50
        for j in F:
            for a in arrivals:
                bsh = pulp.LpVariable(f"bsh_{j}_{a}", cat="Binary")
                bsu = pulp.LpVariable(f"bsu_{j}_{a}", cat="Binary")
                m += pulp.lpSum(sh[(k, j, a)] for k in F if k != j) <= mbig * bsh
                m += su[(j, a)] <= mbig * bsu
                m += bsh + bsu <= 1

    if budget is not None:
        period = int(cfg["talep"]["demand_period_days"])
        by_period: dict[int, list] = {}
        for a in arrivals:
            by_period.setdefault((a - 1) // period, []).append(a)
        for k_p, arrs in by_period.items():
            m += pulp.lpSum(su[(j, a)] for j in F for a in arrs) <= int(budget), f"sub_budget_{k_p}"

    y: dict[tuple[int, int], pulp.LpVariable] = {}
    if lam > 0:
        for i in F:
            for b in boundaries:
                y[(i, b)] = pulp.LpVariable(f"y_{i}_{b}", cat="Binary")
                m += im[i][b - 1] + ip[i][b - 1] + y[(i, b)] >= 1

    if fix_flows:
        fam = {"sup": sup, "prod": prod}
        for name, var in fam.items():
            if name in fix_flows:
                for i in F:
                    for t in days:
                        m += var[i][t] == int(fix_flows[name].get((i, t), 0))
        if "ship" in fix_flows:
            for k in orders:
                m += ship[k] == int(fix_flows["ship"].get(k, 0))
        if "su" in fix_flows:
            for k, v in su.items():
                m += v == int(fix_flows["su"].get(k, 0))
            extra = {k: v for k, v in fix_flows["su"].items() if k not in su and v}
            if extra:
                raise ValueError(f"İkame teslimatları geleceği bilen planlayıcının karar aralığı dışında kalıyor: {sorted(extra)}")
        if "sh" in fix_flows:
            for k, v in sh.items():
                m += v == int(fix_flows["sh"].get(k, 0))
            extra = {k: v for k, v in fix_flows["sh"].items() if k not in sh and v}
            if extra:
                raise ValueError(f"Paylaşılan malzemenin teslim günleri geleceği bilen planlayıcının karar aralığı dışında kalıyor: {sorted(extra)}")

    hold_expr = step * pulp.lpSum(im[i][b - 1] + ip[i][b - 1] for i in F for b in boundaries)
    if rule == "all_or_nothing":
        lost_expr = pulp.lpSum(1 - z[k] for k in orders)
    else:
        lost_expr = pulp.lpSum(q - ship[k] for k, q in orders.items())
    sub_expr = pulp.lpSum(su.values())
    via_expr = step * pulp.lpSum(y.values())
    m += (h * hold_expr + p * lost_expr + (g if sub_premium_on else 0.0) * sub_expr
          + lam * via_expr)
    m.solve(cbc_cozucu(msg=msg))

    val = pulp.value
    hv = val(hold_expr)
    lv = val(lost_expr) if orders else 0.0
    sv = val(sub_expr) if su else 0.0
    vv = val(via_expr) if y else 0.0
    shipped = {k: (val(ship[k]) if k in ship else 0.0) for k in orders}
    df_eligible = [k for k in orders if k[1] + lt_fc < T]
    df = sum(1 for k in df_eligible if shipped[k] >= orders[k] - 1e-6)
    units_on_time = sum(shipped[k] for k in df_eligible)
    units_demanded = sum(orders.values())
    lost_orders = sum(1 for k in orders if shipped[k] <= 1e-6)
    share_units = sum(val(v) for v in sh.values()) if sh else 0.0
    return {
        "variant": "constrained" if constrained else "free",
        "disrupt": disrupt,
        "status": pulp.LpStatus[m.status],
        "total_cost": round(val(m.objective), 1),
        "holding_cost": round(h * hv, 1),
        "lost_cost": round(p * lv, 1),
        "sub_cost": round((g if sub_premium_on else 0.0) * sv, 1),
        "viability_cost": round(lam * vv, 1),
        "df": int(df),
        "df_eligible": len(df_eligible),
        "orders_total": len(orders),
        "lost_orders": int(lost_orders),
        "lost_units": round(sum(orders[k] - shipped[k] for k in orders), 1),
        "units_demanded": int(units_demanded),
        "unit_fill_rate": round(units_on_time / units_demanded, 4) if units_demanded else 1.0,
        "substitute_units": round(sv, 1),
        "share_units": round(share_units, 1),
        "starved_firm_days": round(vv, 1),
        "step_days": step,
        "rule": rule,
        "lambda": lam,
        "seed": seed,
    }


def solve_env_scenarios(cfg: dict, seed: Optional[int] = None, demand=None, **kw) -> list[dict]:
    """Dört senaryoyu aynı talep dizisiyle çözer."""
    cfg_n = _normalize_keys(cfg)
    if demand is None:
        demand = demand_stream(cfg_n, seed)
    out = []
    for key, label, skw in SCENARIOS:
        r = build_env_oracle(cfg_n, seed=seed, demand=demand, **skw, **kw)
        r["key"] = key
        r["label"] = label
        out.append(r)
    return out


__all__ = ["build_env_oracle", "solve_env_scenarios", "demand_stream", "order_days", "SCENARIOS"]
