"""Ağın yaşayabilirlik kümesinden ilk çıkış zamanını ölçer.
Bir firmanın malzeme ve ürün stokları toplamı eşiğin altına indiğinde ağ kümeden çıkar.
Çıkış gözlenmezse süre simülasyon ufkunda sağdan sansürlenir."""

from __future__ import annotations

import numpy as np

DEFAULT_VIABILITY_THRESHOLD = 1.0


def factory_totals(network) -> dict[str, float]:
    """Her fabrikanın kullanılabilir malzeme ve ürün stoklarını toplar."""
    return {
        f"F{f.factory_id}": float(f.m1_inventory + f.p_inventory)
        for f in network.factories
    }


def simulate_trajectory(
    config: dict,
    action_fn,
    seed: int,
    info_sharing: str = "local",
    *,
    disrupt_active: bool = True,
    **env_kwargs,
) -> dict:
    """Çok ajanlı ortamda her karar adımında fabrika stoklarını kaydeder."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    env = IsnParallelEnv(config, info_sharing=info_sharing, seed=seed,
                         disrupt_active=disrupt_active, **env_kwargs)
    obs, _ = env.reset(seed=seed)

    times = [float(env.t)]
    inv = {node: [val] for node, val in factory_totals(env.network).items()}
    disrupted = [bool(env.network.supplier.is_disrupted)]

    team_r, done, info = 0.0, False, {}
    while not done:
        actions = action_fn(obs, env)
        obs, rew, terms, _truncs, info = env.step(actions)
        team_r += float(next(iter(rew.values())))
        times.append(float(env.t))
        for node, val in factory_totals(env.network).items():
            inv[node].append(val)
        disrupted.append(bool(env.network.supplier.is_disrupted))
        done = (not env.agents) or all(terms.values())

    df = float(next(iter(info.values()))["demand_fulfillment"]) if info else float("nan")
    return {"times": times, "inv": inv, "disrupted": disrupted,
            "horizon": float(env.horizon), "cost": -team_r, "df": df}


def simulate_trajectory_single_agent(
    config: dict,
    predict_fn,
    seed: int,
    *,
    disrupt_active: bool = True,
) -> dict:
    """Merkezi ajanın karar adımlarında fabrika stoklarını kaydeder."""
    from isn_ripple.rl.gym_env import IsnGymEnv

    env = IsnGymEnv(config, disrupt_active=disrupt_active, seed=seed)
    obs, _ = env.reset(seed=seed)

    times = [float(env.t)]
    inv = {node: [val] for node, val in factory_totals(env.network).items()}
    disrupted = [bool(env.network.supplier.is_disrupted)]

    total_r, done, info = 0.0, False, {}
    while not done:
        action = predict_fn(obs)
        obs, r, term, trunc, info = env.step(action)
        total_r += float(r)
        times.append(float(env.t))
        for node, val in factory_totals(env.network).items():
            inv[node].append(val)
        disrupted.append(bool(env.network.supplier.is_disrupted))
        done = bool(term or trunc)

    df = float(info["demand_fulfillment"]) if info else float("nan")
    return {"times": times, "inv": inv, "disrupted": disrupted,
            "horizon": float(env.horizon), "cost": -total_r, "df": df}


def tau_k_from_series(
    times,
    inv: dict[str, list],
    threshold: float,
    t_max: float,
) -> dict:
    """Stok serilerinden ilk çıkış zamanını ve ilk çıkan firmayı belirler."""
    per_node: dict[str, float | None] = {}
    for node, series in inv.items():
        exit_t: float | None = None
        for t, val in zip(times, series, strict=True):
            if val < threshold:
                exit_t = float(t)
                break
        per_node[node] = exit_t

    exits = {n: t for n, t in per_node.items() if t is not None}
    if exits:
        first_node = min(exits, key=lambda n: exits[n])
        return {"tau_k": float(exits[first_node]), "censored": False,
                "per_node": per_node, "first_node": first_node}
    return {"tau_k": float(t_max), "censored": True,
            "per_node": per_node, "first_node": None}


def tau_k_over_seeds(
    config: dict,
    action_fn,
    seeds,
    info_sharing: str = "local",
    threshold: float = DEFAULT_VIABILITY_THRESHOLD,
    **env_kwargs,
) -> dict:
    """Her replikasyonun ilk çıkışını tohum sırasını koruyarak kaydeder."""
    taus, censored, first_nodes, per_node_rows = [], [], [], []
    for seed in seeds:
        traj = simulate_trajectory(config, action_fn, int(seed),
                                   info_sharing=info_sharing, **env_kwargs)
        r = tau_k_from_series(traj["times"], traj["inv"], threshold, traj["horizon"])
        taus.append(r["tau_k"])
        censored.append(r["censored"])
        first_nodes.append(r["first_node"])
        per_node_rows.append(r["per_node"])
    return {"tau_k": np.asarray(taus, dtype=float),
            "censored": np.asarray(censored, dtype=bool),
            "first_nodes": first_nodes, "per_node": per_node_rows}


def aggregate_policy(res: dict, n_boot: int = 10_000, seed: int = 0) -> dict:
    """İlk çıkış zamanının medyanını, güven aralığını ve sansürlü gözlemlerin oranını özetler."""
    from .statistical_tests import bootstrap_ci

    taus = np.asarray(res["tau_k"], dtype=float)
    ci = bootstrap_ci(taus, statistic=np.median, n_boot=n_boot, seed=seed)
    censored = np.asarray(res["censored"], dtype=bool)

    first_counts: dict[str, int] = {}
    for node in res["first_nodes"]:
        key = node if node is not None else "(censored)"
        first_counts[key] = first_counts.get(key, 0) + 1

    return {
        "n": int(taus.size),
        "median": float(ci.point),
        "ci_low": float(ci.low),
        "ci_high": float(ci.high),
        "mean": float(taus.mean()),
        "min": float(taus.min()),
        "max": float(taus.max()),
        "n_censored": int(censored.sum()),
        "censor_rate": float(censored.mean()),
        "first_node_counts": first_counts,
        "values": taus.tolist(),
    }


def pairwise_tau_k(results: dict[str, dict], n_boot: int = 10_000, seed: int = 0) -> list[dict]:
    """Politikaları aynı tohumlarda ikişer ikişer karşılaştırır. Geç çıkış daha iyi sonuç sayılır."""
    import itertools

    from .statistical_tests import compare

    names = list(results.keys())
    out = []
    for a, b in itertools.combinations(names, 2):
        c = compare(results[a]["tau_k"], results[b]["tau_k"], higher_is_better=True,
                    name_a=a, name_b=b, n_boot=n_boot, seed=seed)
        out.append({
            "a": a, "b": b, "mean_a": c.mean_a, "mean_b": c.mean_b,
            "diff_ci": [c.diff_ci.low, c.diff_ci.point, c.diff_ci.high],
            "wilcoxon_p": c.wilcoxon_p, "cohens_dz": c.cohens_dz, "better": c.better,
        })
    return out


def reference_policies() -> dict:
    """Karşılaştırmada kullanılacak referans politikalarını verir."""
    from .crn_runner import BUILTIN_POLICIES
    return dict(BUILTIN_POLICIES)
