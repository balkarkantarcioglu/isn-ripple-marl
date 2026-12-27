"""Geleceği bilen planlayıcı için günlük stok değerlerine göre en düşük maliyeti hesaplar.
Toplam maliyet, stok tutma, kayıp satış ve ikame maliyetlerini kapsar.
Firmalar arasında yoldaki stok için de maliyet yazılır. Yaşayabilirlik cezası yoktur.
Karar anlarındaki stokları esas alan hesap için `b3_oracle_env.py` kullanılır."""

from __future__ import annotations

import pulp

from ..simulation.env import _normalize_keys
from .cozucu import cbc_cozucu

EDGES = [(0, 1), (1, 2), (2, 0)]

EXPECTED_BOUNDS: dict[str, float] = {
    "bozulmasiz_serbest": 324.0,
    "bozulmali_serbest_min": 603.0,
    "bozulmali_serbest_tamservis": 613.8,
    "bozulmali_kisitli_tamservis": 718.2,
}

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


def build_and_solve(cfg, *, disrupt=True, constrained=False, force_full=False,
                    no_collab=False, msg=False):
    """Serbest veya kısıtlı modeli çözer ve maliyeti kalemlerine ayırır."""
    cfg = _normalize_keys(cfg)
    F = list(range(cfg["topoloji"]["n_firms"]))
    T = cfg["simulasyon"]["sim_horizon_days"]
    period = cfg["talep"]["demand_period_days"]
    lt_fc = cfg["lead_time"]["lt_factory_customer"]
    lt_sf = cfg["lead_time"]["lt_supplier_factory"]
    lt_ff = cfg["lead_time"]["lt_factory_factory"]
    init0 = cfg["envanter"]["initial_stock"]
    d_start = cfg["disrupsiyon"]["disrupt_start_day"]
    d_dur = cfg["disrupsiyon"]["disrupt_recovery_duration"]
    h = cfg["maliyet"]["cost_holding_per_unit_day"]
    p = cfg["maliyet"]["cost_lost_sale_per_unit"]
    g = cfg["maliyet"]["cost_substitute_premium"]
    E = list(range(len(EDGES)))

    demand_days = [t for t in range(period, T, period) if t <= T - lt_fc]
    D = set(demand_days)

    def in_disr(x):
        return d_start <= x < d_start + d_dur

    def sup_ok(t):
        if not disrupt:
            return lt_sf <= t <= T - 1
        return (t >= lt_sf) and (not in_disr(t)) and (not in_disr(t - lt_sf))

    steps = set(range(0, T, period))

    m = pulp.LpProblem("isn_oracle", pulp.LpMinimize)
    cat = "Integer" if constrained else "Continuous"
    im_v = pulp.LpVariable.dicts("IM", (F, range(T)), lowBound=0, cat="Continuous")
    ip_v = pulp.LpVariable.dicts("IP", (F, range(T)), lowBound=0, cat="Continuous")
    sup = pulp.LpVariable.dicts("sup", (F, range(T)), lowBound=0, cat=cat)
    prod = pulp.LpVariable.dicts("prod", (F, range(T)), lowBound=0, cat=cat)
    ship = pulp.LpVariable.dicts("ship", (F, range(T)), lowBound=0, cat="Continuous")
    sh = pulp.LpVariable.dicts("share", (E, range(T)), lowBound=0, cat=cat)
    su = pulp.LpVariable.dicts("sub", (E, range(T)), lowBound=0, cat=cat)

    def arr(var, ei, t):
        return var[ei][t - lt_ff] if t - lt_ff >= 0 else 0

    for i in F:
        for t in range(T):
            imp = im_v[i][t - 1] if t > 0 else init0
            ipp = ip_v[i][t - 1] if t > 0 else init0
            in_sh = pulp.lpSum(arr(sh, ei, t) for ei, (a, b) in enumerate(EDGES) if b == i)
            in_su = pulp.lpSum(arr(su, ei, t) for ei, (a, b) in enumerate(EDGES) if b == i)
            out_sh = pulp.lpSum(sh[ei][t] for ei, (a, b) in enumerate(EDGES) if a == i)
            m += im_v[i][t] == imp + sup[i][t] + in_sh + in_su - prod[i][t] - out_sh
            m += ip_v[i][t] == ipp + prod[i][t] - ship[i][t]
            dem = 1 if t in D else 0
            m += ship[i][t] <= dem
            if force_full:
                m += ship[i][t] == dem
            if not sup_ok(t):
                m += sup[i][t] == 0

    if no_collab:
        for ei in E:
            for t in range(T):
                m += sh[ei][t] == 0
                m += su[ei][t] == 0

    if constrained:
        mbig = 50
        for t in range(T):
            if t not in steps:
                for ei in E:
                    m += sh[ei][t] == 0
                    m += su[ei][t] == 0
                for i in F:
                    m += sup[i][t] == 0
        for i in F:
            for t in steps:
                bsh = pulp.LpVariable(f"bsh_{i}_{t}", cat="Binary")
                bsu = pulp.LpVariable(f"bsu_{i}_{t}", cat="Binary")
                out_sh = pulp.lpSum(sh[ei][t] for ei, (a, b) in enumerate(EDGES) if a == i)
                out_su = pulp.lpSum(su[ei][t] for ei, (a, b) in enumerate(EDGES) if a == i)
                m += out_sh <= mbig * bsh
                m += out_su <= mbig * bsu
                m += bsh + bsu <= 1

    # Yoldaki birimlere de stok maliyeti yüklenir.
    def transit_expr(var, ei, t):
        lo = max(0, t - lt_ff + 1)
        return pulp.lpSum(var[ei][tau] for tau in range(lo, t + 1))

    firm_hold = pulp.lpSum(im_v[i][t] + ip_v[i][t] for i in F for t in range(T))
    transit_hold = pulp.lpSum(transit_expr(sh, ei, t) + transit_expr(su, ei, t)
                              for ei in E for t in range(T))
    lost = pulp.lpSum((1 if t in D else 0) - ship[i][t] for i in F for t in range(T))
    subs = pulp.lpSum(su[ei][t] for ei in E for t in range(T))
    m += h * (firm_hold + transit_hold) + p * lost + g * subs

    m.solve(cbc_cozucu(msg=msg))

    def val(x):
        return x.value() if hasattr(x, "value") else x

    firm_h = sum(val(im_v[i][t]) + val(ip_v[i][t]) for i in F for t in range(T))
    transit_h = 0.0
    for ei in E:
        for t in range(T):
            lo = max(0, t - lt_ff + 1)
            transit_h += sum(val(sh[ei][tau]) + val(su[ei][tau]) for tau in range(lo, t + 1))
    hv = firm_h + transit_h
    lv = sum((1 if t in D else 0) - val(ship[i][t]) for i in F for t in range(T))
    sv = sum(val(su[ei][t]) for ei in E for t in range(T))
    fulfilled = sum(val(ship[i][t]) for i in F for t in range(T))
    return {
        "variant": "constrained" if constrained else "free",
        "disrupt": disrupt,
        "status": pulp.LpStatus[m.status],
        "total_cost": round(pulp.value(m.objective), 1),
        "holding_cost": round(h * hv, 1),
        "lost_cost": round(p * lv, 1),
        "sub_cost": round(g * sv, 1),
        "demand_total": len(demand_days) * len(F),
        "fulfilled": round(fulfilled, 1),
        "lost_units": round(lv, 1),
        "substitute_units": round(sv, 1),
    }


def solve_all(cfg) -> list[dict]:
    """Dört senaryonun sonuçlarını senaryo adı ve etiketiyle döndürür."""
    out = []
    for key, label, kw in SCENARIOS:
        r = build_and_solve(cfg, **kw)
        r["key"] = key
        r["label"] = label
        out.append(r)
    return out


__all__ = ["build_and_solve", "solve_all", "SCENARIOS", "EXPECTED_BOUNDS", "EDGES"]
