"""Ortak ikame kapasitesiyle sınırlı firmaların kararlarını birlikte hesaplar.
Kapasite her talep döneminde yenilenir. Firmalar kapasiteyi teslimat sırasında kullanır.
Aynı gün gelen istekler firma sırasına göre karşılanır.
Bir firmaya ayrılan miktar diğer firmalara kalacak kapasiteyi belirler."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..simulation.env import _normalize_keys
from .dp_central import (
    Physics,
    _core,
    _day_transition,
    demand_pmf,
    physics_from_cfg,
    solve_dp_central,
)
from .dp_rl_space import (
    SUBSTITUTE,
    WAIT,
    RlSpec,
    _apply_action,
    _day_events,
    rl_spec_from_cfg,
)

_BIG = 10 ** 6


def substitute_budget(cfg: dict) -> Optional[int]:
    """Dönemlik ikame kapasitesini verir. `None` kapasitenin sınırsız olduğunu gösterir."""
    cfg = _normalize_keys(cfg)
    uret = cfg.get("uretim", {}) or {}
    cap = uret.get("substitute_capacity_per_period")
    return None if cap is None else int(cap)


def _period_of(cfg: dict) -> int:
    return int(_normalize_keys(cfg)["talep"]["demand_period_days"])


def _joint_pmf(pmf: dict[int, float], n: int) -> list[tuple[tuple[int, ...], float]]:
    items = sorted(pmf.items())
    out = []
    for combo in itertools.product(range(len(items)), repeat=n):
        pr = 1.0
        for k in combo:
            pr *= items[k][1]
        out.append((combo, pr))
    return out


def pmf_probs(pmf: dict[int, float]) -> dict[int, float]:
    """Sipariş miktarlarını küçükten büyüğe sıralayıp her sıraya karşılık gelen olasılığı verir."""
    items = sorted(pmf.items())
    return {k: p for k, (_, p) in enumerate(items)}


def _reset(t: int, period: int) -> bool:
    return t > 0 and t % period == 0


@dataclass
class DPRlJointResult:
    value: float
    total: float
    n_states: int
    n_states_max_day: int
    seconds: float
    budget: Optional[int]
    pmf: dict[int, float]
    spec: RlSpec = field(repr=False)
    n_firms: int = 3
    period: int = 3
    _days: list = field(default_factory=list, repr=False)
    _states: list = field(default_factory=list, repr=False)


class _FirmTablesRl:
    """Kısıtlı DP için bir firmanın her gün erişebileceği durumları ve geçişleri saklar."""

    def __init__(self, spec: RlSpec, pmf: dict[int, float], dcap: Optional[int] = None):
        self.spec, ph = spec, spec.ph
        self.dcap = dcap
        self.qvals = sorted(pmf)
        self.order = set(ph.order_days)
        T, L = ph.T, ph.lt_ff
        S = [(ph.init, ph.init, (0, 0), tuple([0] * L))]
        self.states: list[list[tuple]] = []
        self.index: list[dict] = []
        self.req: list[np.ndarray] = []
        self.can_sub: list[np.ndarray] = []
        self.nxt: list[list[np.ndarray]] = []
        self.cost: list[list[np.ndarray]] = []
        for t in range(T):
            self.states.append(S)
            idx = {s: k for k, s in enumerate(S)}
            self.index.append(idx)
            qs = self.qvals if t in self.order else [0]
            Dmax = max(c[0] for (_, _, _, c) in S)
            if self.dcap is not None:
                Dmax = min(Dmax, self.dcap)
            nxt_states: dict[tuple, int] = {}
            n_i = len(S)
            nxt_a = [np.full((n_i, Dmax + 1, len(qs)), -1, dtype=np.int32) for _ in range(2)]
            cost_a = [np.zeros((n_i, Dmax + 1, len(qs)), dtype=np.float64) for _ in range(2)]
            req = np.zeros(n_i, dtype=np.int32)
            can = np.zeros(n_i, dtype=bool)
            for k, (m1, p, sup, col) in enumerate(S):
                req[k] = col[0]
                wait_ext = tuple(col) + (0,)
                sub_ext = _apply_action(spec, t, m1, col, SUBSTITUTE) if spec.rl_can_act(t) else wait_ext
                can[k] = sub_ext != wait_ext
                for a, ext in ((WAIT, wait_ext), (SUBSTITUTE, sub_ext)):
                    for d in range(Dmax + 1):
                        de = min(d, col[0])
                        ce = (de,) + tuple(ext[1:])
                        for qi, q in enumerate(qs):
                            m1n, pn, supn, coln, c, _ = _day_events(spec, t, m1, p, sup, ce, q)
                            ns = (m1n, pn, supn, coln)
                            j = nxt_states.setdefault(ns, len(nxt_states))
                            nxt_a[a][k, d, qi] = j
                            cost_a[a][k, d, qi] = c
            self.req.append(req)
            self.can_sub.append(can)
            self.nxt.append(nxt_a)
            self.cost.append(cost_a)
            self.D = getattr(self, 'D', [])
            self.D.append(Dmax + 1)
            S = list(nxt_states.keys())
        self.states.append(S)


def _grid_deliveries(req_lists: list[np.ndarray], bvals: np.ndarray, n: int):
    """Her kapasite düzeyinde teslim edilecek miktarları firma sırasına göre hesaplar."""
    b = bvals.reshape((-1,) + (1,) * n).astype(np.int64)
    ds = []
    for k in range(n):
        shape = [1] * (n + 1)
        shape[k + 1] = -1
        r = req_lists[k].reshape(shape)
        d = np.minimum(r, b)
        ds.append(d)
        b = b - d
    return ds, b


def solve_dp_rl_joint(cfg: dict, *, disrupt: bool = True, tta: Optional[int] = None,
                      viability_weight: Optional[float] = None,
                      pmf: Optional[dict[int, float]] = None,
                      budget="cfg", verbose: bool = False) -> DPRlJointResult:
    """Kısıtlı DP ile firmaların durumlarını ve kalan ikame kapasitesini birlikte değerlendirir."""
    t0 = time.perf_counter()
    spec = rl_spec_from_cfg(cfg, disrupt=disrupt, tta=tta, viability_weight=viability_weight)
    cap = substitute_budget(cfg) if budget == "cfg" else budget
    ph = spec.ph
    n = ph.n_firms
    period = _period_of(cfg)
    pmf = demand_pmf(cfg) if pmf is None else dict(pmf)
    jpmf = _joint_pmf(pmf, n)
    tab = _FirmTablesRl(spec, pmf, dcap=cap)
    T = ph.T
    all_combos = list(itertools.product((WAIT, SUBSTITUTE), repeat=n))
    wait_combo = tuple([WAIT] * n)
    bvals = np.array([_BIG]) if cap is None else np.arange(int(cap) + 1)
    B = len(bvals)
    sizes = [len(tab.states[t]) for t in range(T + 1)]

    def grid_shape(t):
        return (B,) + (sizes[t],) * n

    V_next = np.zeros(grid_shape(T), dtype=np.float64)
    dense_policy: list = [None] * T
    n_cells = 0
    max_day = 0
    last = n - 1
    for t in range(T - 1, -1, -1):
        N = sizes[t]
        D = tab.D[t]
        idx = [np.arange(N) for _ in range(n)]
        ds, brem = _grid_deliveries([tab.req[t]] * n, bvals, n)
        if cap is not None and _reset(t, period):
            brem = np.full_like(brem, int(cap))
        b_next = np.zeros_like(brem) if cap is None else brem
        outs = jpmf if t in tab.order else [(tuple([0] * n), 1.0)]
        combos = all_combos if spec.rl_can_act(t) else [wait_combo]
        acts_last = sorted({c[last] for c in combos})
        qlast = sorted({o[0][last] for o in outs})
        plast = {q: pmf_probs(pmf)[q] if len(outs) > 1 else 1.0 for q in qlast}
        # Son firmanın talebi üzerinden beklenen değer bir kez hesaplanır.
        Vbar: dict[int, np.ndarray] = {}
        cbar: dict[int, np.ndarray] = {}
        for a in acts_last:
            J = tab.nxt[t][a]
            acc = None
            cacc = np.zeros((N, D))
            for q in qlast:
                g = np.take(V_next, J[:, :, q], axis=-1)
                acc = g * plast[q] if acc is None else acc + g * plast[q]
                cacc += plast[q] * tab.cost[t][a][:, :, q]
            Vbar[a] = acc.reshape(-1)
            cbar[a] = cacc
        tail = (idx[last].reshape([1] * n + [-1]) * D + ds[last]).astype(np.int64)
        head_strides = [N * D]
        for _ in range(n - 1):
            head_strides.insert(0, head_strides[0] * sizes[t + 1])
        head_outs = sorted({o[0][:last] for o in outs})
        pouts = {o[:last]: pr / plast[o[last]] for o, pr in outs}
        best = np.full(grid_shape(t), np.inf)
        best_a = np.zeros(grid_shape(t), dtype=np.int8)
        for ci, combo in enumerate(combos):
            exp = np.zeros(grid_shape(t))
            for ho in head_outs:
                pr = pouts[ho]
                head = b_next * head_strides[0]
                c = 0.0
                for k in range(last):
                    shape = [1] * (n + 1)
                    shape[k + 1] = -1
                    ik = idx[k].reshape(shape)
                    j = tab.nxt[t][combo[k]][ik, ds[k], ho[k]]
                    head = head + j.astype(np.int64) * head_strides[k + 1]
                    c = c + tab.cost[t][combo[k]][ik, ds[k], ho[k]]
                lin = head + tail
                exp += pr * (c + Vbar[combo[last]][lin])
            shape = [1] * (n + 1)
            shape[last + 1] = -1
            exp += cbar[combo[last]][idx[last].reshape(shape), ds[last]]
            better = exp < best - 1e-12
            best = np.where(better, exp, best)
            if len(combos) > 1:
                best_a = np.where(better, np.int8(ci), best_a)
        dense_policy[t] = (best_a if len(combos) > 1 else None, combos)
        V_next = best
        n_cells += best.size
        max_day = max(max_day, best.size)
        if verbose and t % 10 == 0:
            print(f"  Geri hesaplama t={t:3d} ızgara={best.size:>10d} süre={time.perf_counter() - t0:6.0f} s", flush=True)
    value = float(V_next.reshape(-1)[0])
    if cap is not None:
        value = float(V_next[int(cap)].reshape(-1)[0])

    sparse: list = [None] * T
    cur = np.array([_encode1(int(cap) if cap is not None else 0, [0] * n, sizes[0])])
    for t in range(T):
        N = sizes[t]
        b_i, idxs = _decode(cur, [N] * n)
        b = bvals[b_i]
        best_a, combos = dense_policy[t]
        if best_a is None:
            act = np.zeros(len(cur), dtype=np.int8)
        else:
            act = best_a[(b_i,) + tuple(idxs)]
        sparse[t] = {"keys": cur, "act": act, "combos": combos}
        ds, brem = [], b.astype(np.int64).copy()
        for k in range(n):
            d = np.minimum(tab.req[t][idxs[k]], brem)
            ds.append(d)
            brem = brem - d
        if cap is not None and _reset(t, period):
            brem = np.full_like(brem, int(cap))
        bn = np.zeros_like(brem) if cap is None else brem
        outs = jpmf if t in tab.order else [(tuple([0] * n), 1.0)]
        acc = np.empty(0, dtype=np.int64)
        for ci, combo in enumerate(combos):
            sel = act == ci
            if not sel.any():
                continue
            for qidx, _ in outs:
                js = [tab.nxt[t][combo[k]][idxs[k][sel], ds[k][sel], qidx[k]] for k in range(n)]
                acc = np.union1d(acc, _encode(bn[sel], js, [sizes[t + 1]] * n))
        cur = acc
    del dense_policy
    res = DPRlJointResult(value=round(value, 4), total=round(value, 4), n_states=n_cells,
                          n_states_max_day=max_day, seconds=time.perf_counter() - t0, budget=cap,
                          pmf=pmf, spec=spec, n_firms=n, period=period,
                          _days=sparse, _states=tab.states)
    res._sizes = sizes            # type: ignore[attr-defined]
    res._index = tab.index        # type: ignore[attr-defined]
    return res


def _encode(b, idxs: list[np.ndarray], sizes: list[int]) -> np.ndarray:
    key = np.asarray(b).astype(np.int64)
    for i, m in zip(idxs, sizes):
        key = key * m + i
    return key


def _encode1(b: int, idxs: list[int], size: int) -> int:
    key = int(b)
    for i in idxs:
        key = key * size + i
    return key


def _decode(key: np.ndarray, sizes: list[int]):
    idxs = []
    k = key.copy()
    for m in reversed(sizes):
        idxs.append(k % m)
        k //= m
    return k, list(reversed(idxs))


def _lookup_action(res: DPRlJointResult, t: int, b, firms: tuple) -> tuple:
    n = res.n_firms
    try:
        idxs = [res._index[t][f] for f in firms]     # type: ignore[attr-defined]
    except KeyError:
        return tuple([WAIT] * n)
    bi = 0 if res.budget is None else int(b)
    key = _encode1(bi, idxs, res._sizes[t])         # type: ignore[attr-defined]
    d = res._days[t]
    pos = int(np.searchsorted(d["keys"], key))
    if pos >= len(d["keys"]) or d["keys"][pos] != key:
        return tuple([WAIT] * n)
    return d["combos"][int(d["act"][pos])]


def _joint_day(spec: RlSpec, t: int, firms: tuple, b, qs: tuple, period: int, cap):
    """Günün olaylarını işleyip firma durumlarını ve kalan kapasiteyi günceller."""
    cost, new, shipped, deliv = 0.0, [], [], []
    for i, (m1, p, sup, col) in enumerate(firms):
        req = col[0]
        d = req if b is None else min(req, b)
        if b is not None:
            b -= d
        deliv.append(d)
        m1n, pn, supn, coln, c, sh = _day_events(spec, t, m1, p, sup, (d,) + tuple(col[1:]), qs[i])
        cost += c
        shipped.append(sh)
        new.append((m1n, pn, supn, coln))
    if b is not None and _reset(t, period):
        b = cap
    return tuple(new), b, cost, shipped, deliv


def simulate_rl_joint(res: DPRlJointResult, demand: dict[tuple[int, int], int],
                      fixed_action: Optional[int] = None) -> dict:
    """Verilen talep dizisinde ortak politikayı veya sabit bir eylemi uygular."""
    spec, ph = res.spec, res.spec.ph
    n, period, cap = res.n_firms, res.period, res.budget
    order_set = set(ph.order_days)
    firms = tuple((ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)) for _ in range(n))
    b = cap
    total, sub_units, df, lost = 0.0, 0, 0, 0
    for t in range(ph.T):
        acts = tuple([fixed_action] * n) if fixed_action is not None else _lookup_action(res, t, b, firms)
        ext = tuple((m1, p, sup, _apply_action(spec, t, m1, col, a))
                    for (m1, p, sup, col), a in zip(firms, acts))
        qs = tuple(int(demand.get((i, t), 0)) if t in order_set else 0 for i in range(n))
        firms, b, c, shipped, deliv = _joint_day(spec, t, ext, b, qs, period, cap)
        total += c
        sub_units += sum(deliv)
        for i in range(n):
            if qs[i] > 0:
                if shipped[i] >= qs[i] and t + ph.lt_fc < ph.T:
                    df += 1
                if shipped[i] == 0:
                    lost += 1
    return {"total_cost": round(total, 1), "df": df, "lost_orders": lost, "substitute_units": sub_units}


def drive_env_joint(res: DPRlJointResult, cfg: dict, *, seed: int = 0,
                    fixed_action: Optional[int] = None, check_state: bool = True) -> dict:
    """Ortak politikayı simülasyonda uygular ve stoklarla kalan kapasiteyi izler."""
    from ..rl.pettingzoo_env import IsnParallelEnv
    spec, ph = res.spec, res.spec.ph
    n, period, cap = res.n_firms, res.period, res.budget
    cfg = _normalize_keys(cfg)
    env = IsnParallelEnv(cfg, seed=seed, collab_manual=True, disrupt_active=ph.disrupt, tta=spec.tta)
    env.reset(seed=seed)
    firms = tuple((ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)) for _ in range(n))
    b = cap
    cost, done, info, mism = 0.0, False, {}, []
    order_set = set(ph.order_days)
    while not done:
        t = env.t
        acts = tuple([fixed_action] * n) if fixed_action is not None else _lookup_action(res, t, b, firms)
        env_acts = {ag: env.code_for("substitute" if a == SUBSTITUTE else "wait")
                    for ag, a in zip(env.agents, acts)}
        cur = tuple((m1, p, sup, _apply_action(spec, t, m1, col, a))
                    for (m1, p, sup, col), a in zip(firms, acts))
        seen = {}
        m = env.metrics
        orig = m.record_demand

        def rec(order, _seen=seen, _orig=orig):
            _seen[(order.customer_id, int(order.placed_at))] = int(order.quantity)
            _orig(order)
        m.record_demand = rec
        _, rew, _, _, info = env.step(env_acts)
        m.record_demand = orig
        cost += -next(iter(rew.values()))
        for d in range(t, env.t):
            if d > t:
                cur = tuple((m1, p, sup, tuple(col) + (0,)) for (m1, p, sup, col) in cur)
            qs = tuple(seen.get((i, d), 0) if d in order_set else 0 for i in range(n))
            cur, b, _, _, _ = _joint_day(spec, d, cur, b, qs, period, cap)
        firms = cur
        if check_state:
            for i, f in enumerate(env.network.factories):
                if (f.m1_inventory, f.p_inventory) != (firms[i][0], firms[i][1]):
                    mism.append((t, i, (f.m1_inventory, f.p_inventory), (firms[i][0], firms[i][1])))
            if cap is not None and env.network.collaboration.sub_remaining != b:
                mism.append((t, "budget", env.network.collaboration.sub_remaining, b))
        done = not env.agents
    return {"total_cost": round(cost, 1), "df": next(iter(info.values()))["demand_fulfillment"],
            "substitute_units": env.network.collaboration.substitute_units,
            "lost_orders": len(env.metrics.lost_sales), "state_mismatches": mism}


__all__ = ["solve_dp_rl_joint", "simulate_rl_joint", "drive_env_joint", "substitute_budget",
           "DPRlJointResult"]


@dataclass
class DPCentralJointResult:
    value: float
    total: float
    value_iter0: float
    n_iter: int
    n_states: int
    n_pipe_max_day: int
    seconds: float
    budget: Optional[int]
    cap_inv: int
    cap_order: int
    t_join: int
    pmf: dict[int, float]
    physics: Physics = field(repr=False)
    entry_value: np.ndarray = field(repr=False)
    pre_policy: list = field(default_factory=list, repr=False)
    pre_entry: list = field(default_factory=list, repr=False)
    pre_cost: list = field(default_factory=list, repr=False)
    _joint: dict = field(default_factory=dict, repr=False)


def _shift_pipe(pipe: tuple, add_slot: int, q: int) -> tuple:
    ext = list(pipe) + [0]
    ext[add_slot] += q
    return tuple(ext[1:])


def _period_key(day: int, period: int) -> int:
    """Varışın hangi döneme düştüğünü belirler. Sınır günündeki teslimat kapasite yenilenmeden yapılır."""
    return (day - 1) // period


def _committed(pipes: tuple, t: int, arr_day: int, period: int) -> int:
    """Tüm firmaların aynı dönemde teslim alacağı yoldaki miktarları toplar."""
    pk = _period_key(arr_day, period)
    tot = 0
    for pipe in pipes:
        for s, v in enumerate(pipe):
            if v and _period_key(t + s, period) == pk:
                tot += v
    return tot


def _entry_distribution(ph: Physics, pmf: dict[int, float], policy: dict, t_end: int,
                        cap_inv: int) -> tuple[np.ndarray, float]:
    """İş birliği dönemine girerken stok dağılımını ve o ana kadarki beklenen maliyeti hesaplar."""
    pmf_items = sorted(pmf.items())
    order_set = set(ph.order_days)
    dist = {(2 * ph.init, tuple([0] * ph.pipe_len)): 1.0}
    exp_cost = 0.0
    for t in range(t_end):
        nxt: dict[tuple, float] = {}
        for (I, pipe), pr in dist.items():
            qs, qc, shp = policy[(t, I, pipe)]
            early, late, pipe1 = ph.advance(pipe, qs, qc)
            I1 = I + early
            exp_cost += pr * ph.g * qc
            outs = pmf_items if t in order_set else [(0, 1.0)]
            for q, pq in outs:
                I2, c = _day_transition(ph, t, I1, q, shp, late)
                exp_cost += pr * pq * c
                nxt[(I2, pipe1)] = nxt.get((I2, pipe1), 0.0) + pr * pq
        dist = nxt
    entry = np.zeros(cap_inv + 1)
    for (I, pipe), pr in dist.items():
        if any(pipe):
            raise ValueError("Giriş gününde yolda sipariş var.")
        entry[I] += pr
    return entry, exp_cost


def _firm_ops(ph: Physics, pmf: dict[int, float], t: int, cap_inv: int, arr_max: int):
    """Her varış miktarı için stok geçiş olasılıklarını ve beklenen maliyetleri hesaplar."""
    pmf_items = sorted(pmf.items())
    outs = pmf_items if t in set(ph.order_days) else [(0, 1.0)]
    ops = {}
    for arr in range(arr_max + 1):
        M = np.zeros((cap_inv + 1, cap_inv + 1))
        c = np.zeros(cap_inv + 1)
        for I in range(cap_inv + 1):
            I1 = min(I + arr, cap_inv)
            for q, pq in outs:
                I2, cc = _day_transition(ph, t, I1, q, True)
                M[I, I2] += pq
                c[I] += pq * cc
        ops[arr] = (M, c)
    return ops


def solve_dp_central_joint(cfg: dict, *, disrupt: bool = True, cap_inv: int = 10, cap_order: int = 4,
                           viability_weight: Optional[float] = None,
                           pmf: Optional[dict[int, float]] = None, budget="cfg",
                           max_iter: int = 30, tol: float = 1e-9,
                           verbose: bool = False,
                           varis_siparisten_sonra: bool = False) -> DPCentralJointResult:
    """İş birliği döneminde serbest DP’yi ortak çözer. Öncesinde her firmanın politikasını sırayla günceller."""
    t0 = time.perf_counter()
    ph = physics_from_cfg(cfg, disrupt=disrupt, viability_weight=viability_weight,
                          varis_siparisten_sonra=varis_siparisten_sonra)
    pmf = demand_pmf(cfg) if pmf is None else dict(pmf)
    cap = substitute_budget(cfg) if budget == "cfg" else budget
    period = _period_of(cfg)
    n, L, T = ph.n_firms, ph.L, ph.T
    if ph.lt_ff < period:
        raise ValueError("Ortak serbest DP için lt_ff >= demand_period_days olmalı. Böylece ayrılan ikame kapasitesi yoldaki siparişlerden izlenebilir.")
    if not ph.disrupt:
        raise ValueError("Kesinti yoksa ikame kapasitesi kısıtı uygulanmaz. solve_dp_central kullanın.")
    t_join = ph.d_start
    for s in range(1, L):
        if ph.sup_ok(t_join + s) and t_join + s - ph.lt_sf < t_join:
            raise ValueError("Giriş gününde yolda tedarik siparişi olduğu için t_join varsayımı sağlanmıyor.")
    if any(ph.sup_ok(x) for x in range(t_join, T)):
        raise ValueError("Karar aralığında tedarik siparişi ulaşabilir. Ortak DP bu durumu modellemiyor.")
    u_max = cap_order if cap is None else min(cap_order, int(cap))
    grid = (cap_inv + 1,) * n

    pipes_by_day: list[list[tuple]] = [[tuple(tuple([0] * L) for _ in range(n))]]
    ulists_by_day: list[dict] = []
    for t in range(t_join, T):
        cur = pipes_by_day[-1]
        can_c = ph.window(t) and t + ph.lt_ff < T
        nxt: dict[tuple, int] = {}
        ul: dict = {}
        for pi in cur:
            if can_c:
                avail = u_max * n if cap is None else int(cap) - _committed(pi, t, t + ph.lt_ff, period)
                us = [u for u in itertools.product(range(u_max + 1), repeat=n) if sum(u) <= avail]
            else:
                us = [tuple([0] * n)]
            nx = []
            for u in us:
                pn = tuple(_shift_pipe(pi[k], ph.lt_ff, u[k]) for k in range(n))
                j = nxt.setdefault(pn, len(nxt))
                nx.append((u, j))
            ul[pi] = nx
        ulists_by_day.append(ul)
        pipes_by_day.append(list(nxt.keys()))
    n_pipe_max = max(len(p) for p in pipes_by_day)

    V_next = np.zeros((len(pipes_by_day[-1]),) + grid)
    joint: dict = {}
    n_cells = 0
    for di in range(T - 1, t_join - 1, -1):
        t = di
        k_day = t - t_join
        cur = pipes_by_day[k_day]
        ul = ulists_by_day[k_day]
        ops = _firm_ops(ph, pmf, t, cap_inv, u_max)
        V_t = np.empty((len(cur),) + grid)
        pol_t = np.zeros((len(cur),) + grid, dtype=np.int8)
        Ivec = np.arange(cap_inv + 1)
        for pidx, pi in enumerate(cur):
            arrs = [pi[k][0] for k in range(n)]
            load = [sum(pi[k]) for k in range(n)]
            cands = ul[pi]
            Vs = np.stack([V_next[j] for _, j in cands])
            X = Vs
            for k in range(n):
                M, _ = ops[arrs[k]]
                X = np.moveaxis(np.tensordot(X, M, axes=([k + 1], [1])), -1, k + 1)
            for ui, (u, _) in enumerate(cands):
                add = ph.g * sum(u)
                for k in range(n):
                    _, c = ops[arrs[k]]
                    shape = [1] * n
                    shape[k] = -1
                    X[ui] += c.reshape(shape)
                    if u[k] > 0:
                        bad = (Ivec + load[k] + u[k]) > cap_inv
                        if bad.any():
                            sl = [slice(None)] * n
                            sl[k] = bad
                            X[ui][tuple(sl)] = np.inf
                X[ui] += add
            best_i = np.argmin(X, axis=0)
            best = np.take_along_axis(X, best_i[None], axis=0)[0]
            V_t[pidx] = best
            pol_t[pidx] = best_i.astype(np.int8)
        joint[t] = {"pipes": cur, "index": {p: i for i, p in enumerate(cur)}, "u": ul, "policy": pol_t}
        V_next = V_t
        n_cells += V_t.size
        if verbose and t % 10 == 0:
            print(f"  Ortak DP, geri hesaplama t={t:3d} yoldaki sipariş durumları={len(cur):>6d} hücre={V_t.size:>10d} süre={time.perf_counter() - t0:5.0f} s",
                  flush=True)
    V_entry = V_next[0]

    base = solve_dp_central(cfg, disrupt=disrupt, cap_inv=cap_inv, cap_order=cap_order,
                            viability_weight=viability_weight, pmf=pmf,
                            varis_siparisten_sonra=varis_siparisten_sonra)
    entries, pre_cost, pre_pol = [], [], []
    for _k in range(n):
        e, c = _entry_distribution(ph, pmf, base.policy, t_join, cap_inv)
        entries.append(e)
        pre_cost.append(c)
        pre_pol.append(base.policy)

    def total_value():
        return float(sum(pre_cost)) + float(_contract_all(V_entry, entries))

    def terminal_for(k):
        return _contract_except(V_entry, entries, k)

    value_iter0 = total_value()
    prev = value_iter0
    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        for k in range(n):
            W = terminal_for(k)
            val, memo, pol, _ = _core(ph, pmf, cap_inv, cap_order, "auto", 0, 2 * ph.init,
                                      tuple([0] * ph.pipe_len), t_end=t_join, terminal=W)
            e, c = _entry_distribution(ph, pmf, pol, t_join, cap_inv)
            entries[k], pre_cost[k], pre_pol[k] = e, c, pol
        cur_val = total_value()
        if verbose:
            print(f"  Karar aralığından önceki yineleme {n_iter}: toplam {cur_val:.4f} (önceki {prev:.4f})", flush=True)
        if abs(cur_val - prev) < tol:
            break
        prev = cur_val
    value = total_value()
    out = DPCentralJointResult(value=round(value, 4), total=round(value, 4),
                                value_iter0=round(value_iter0, 4), n_iter=n_iter, n_states=n_cells,
                                n_pipe_max_day=n_pipe_max, seconds=time.perf_counter() - t0,
                                budget=cap, cap_inv=cap_inv, cap_order=cap_order, t_join=t_join,
                                pmf=pmf, physics=ph, entry_value=V_entry, pre_policy=pre_pol,
                                pre_entry=entries, pre_cost=pre_cost, _joint=joint)
    out._period = period   # type: ignore[attr-defined]
    return out


def simulate_central_joint(res: DPCentralJointResult, demand: dict[tuple[int, int], int]) -> dict:
    """Serbest DP ile bulunan ortak politikayı verilen talep dizisiyle uygular."""
    ph = res.physics
    n, L, T = ph.n_firms, ph.L, ph.T
    period = _period_of_ph(res)
    order_set = set(ph.order_days)
    flows = {"sup": {}, "prod": {}, "ship": {}, "su": {}, "sh": {}}
    tot = dict(hold=0.0, lost=0.0, sub=0.0, via=0.0, sub_units=0, df=0, lost_orders=0,
               lost_units=0, units_demanded=0, units_on_time=0)
    I = [2 * ph.init] * n
    pipe = [tuple([0] * ph.pipe_len) for _ in range(n)]
    ip = [ph.init] * n
    budget_used: dict[int, int] = {}

    def day(i, t, qs, qc, shp, joint_part=False):
        if joint_part:
            ext = list(pipe[i]) + [0]
            ext[ph.lt_ff] += qc
            early, late, nxt = ext[0], 0, tuple(ext[1:])
        else:
            early, late, nxt = ph.advance(pipe[i], qs, qc)
        if qs:
            flows["sup"][(i, t + ph.lt_sf)] = qs
        if qc:
            flows["su"][(i, t + ph.lt_ff)] = qc
            tot["sub"] += ph.g * qc
            tot["sub_units"] += qc
            pk = _period_key(t + ph.lt_ff, period)
            budget_used[pk] = budget_used.get(pk, 0) + qc
        I1 = I[i] + early
        pipe[i] = nxt
        q = int(demand.get((i, t), 0)) if t in order_set else 0
        I2, c = _day_transition(ph, t, I1, q, shp, late)
        shipped = I1 + late - I2
        if q > 0:
            tot["units_demanded"] += q
            flows["ship"][(i, t)] = shipped
            pr = max(0, shipped - ip[i])
            if pr:
                flows["prod"][(i, t)] = pr
            ip[i] = ip[i] + pr - shipped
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
            if t + ph.lt_fc < T:
                tot["units_on_time"] += shipped
                if shipped >= q:
                    tot["df"] += 1
        if ph.charged(t):
            tot["hold"] += ph.h * ph.step * I2
            if I2 == 0:
                tot["via"] += ph.lam * ph.step
        I[i] = I2

    for t in range(res.t_join):
        for i in range(n):
            key = (t, I[i], pipe[i])
            pol = res.pre_policy[i]
            if key not in pol:
                _, _, pol2, _ = _core(ph, res.pmf, res.cap_inv, res.cap_order, "auto", t, I[i], pipe[i],
                                      t_end=res.t_join, terminal=_terminal_of(res, i))
                for kk, vv in pol2.items():
                    pol.setdefault(kk, vv)
            qs, qc, shp = pol[key]
            day(i, t, qs, qc, shp)
    if any(any(p) for p in pipe):
        raise ValueError("Karar aralığının başında yolda sipariş var.")
    pipe = [tuple([0] * L) for _ in range(n)]
    for t in range(res.t_join, T):
        J = res._joint[t]
        pi = tuple(pipe)
        pidx = J["index"][pi]
        ui = int(J["policy"][pidx][tuple(I)])
        u, _ = J["u"][pi][ui]
        for i in range(n):
            day(i, t, 0, u[i], True, joint_part=True)
    total = tot["hold"] + tot["lost"] + tot["sub"] + tot["via"]
    if res.budget is not None:
        assert all(v <= res.budget for v in budget_used.values()), budget_used
    return {
        "total_cost": round(total, 1), "holding_cost": round(tot["hold"], 1),
        "lost_cost": round(tot["lost"], 1), "sub_cost": round(tot["sub"], 1),
        "viability_cost": round(tot["via"], 1), "substitute_units": tot["sub_units"],
        "df": tot["df"], "lost_orders": tot["lost_orders"], "lost_units": tot["lost_units"],
        "unit_fill_rate": round(tot["units_on_time"] / tot["units_demanded"], 4)
        if tot["units_demanded"] else 1.0,
        "flows": flows, "budget_used_max": max(budget_used.values()) if budget_used else 0,
    }


def _period_of_ph(res: DPCentralJointResult) -> int:
    return res._period if hasattr(res, "_period") else 3


def _terminal_of(res: DPCentralJointResult, k: int) -> np.ndarray:
    return _contract_except(res.entry_value, res.pre_entry, k)


def _contract_all(V: np.ndarray, dists: list) -> float:
    letters = "abcdefgh"[: V.ndim]
    return float(np.einsum(letters + "," + ",".join(letters), V, *dists))


def _contract_except(V: np.ndarray, dists: list, k: int) -> np.ndarray:
    letters = "abcdefgh"[: V.ndim]
    others = [letters[j] for j in range(V.ndim) if j != k]
    if not others:
        return np.asarray(V, dtype=float)
    return np.einsum(letters + "," + ",".join(others) + "->" + letters[k], V,
                     *[dists[j] for j in range(V.ndim) if j != k])


__all__ += ["solve_dp_central_joint", "simulate_central_joint", "DPCentralJointResult"]
