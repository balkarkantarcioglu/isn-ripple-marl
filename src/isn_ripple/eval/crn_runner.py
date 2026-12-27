"""Politikaları aynı rastgele sayı tohumlarıyla eşleştirerek karşılaştırır."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

ActionFn = Callable[[dict, object], dict]


def noop_policy(obs, env) -> dict:
    """Her ajan için beklemeyi seçer."""
    return {a: 0 for a in env.agents}


def greedy_substitute_policy(obs, env) -> dict:
    """Her ajan için koşulsuz ikameyi seçer. Eylemin uygulanacağı zamanı ortam belirler."""
    code = env.code_for("substitute") if hasattr(env, "code_for") else 3
    return {a: code for a in env.agents}


BUILTIN_POLICIES: dict[str, ActionFn] = {
    "B0_noop": noop_policy,
    "B2_greedy_substitute": greedy_substitute_policy,
}


def rollout(
    config: dict,
    action_fn: ActionFn,
    seed: int,
    info_sharing: str = "local",
    **env_kwargs,
) -> dict:
    """Bir replikasyonun maliyetini ve sipariş ile birim bazında karşılama ölçülerini verir."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    env = IsnParallelEnv(config, info_sharing=info_sharing, seed=seed, **env_kwargs)
    obs, _ = env.reset(seed=seed)
    team_r, done, info = 0.0, False, {}
    while not done:
        actions = action_fn(obs, env)
        obs, rew, terms, truncs, info = env.step(actions)
        team_r += float(next(iter(rew.values())))
        done = (not env.agents) or all(terms.values())
    first = next(iter(info.values()))
    df = float(first["demand_fulfillment"])
    return {"cost": -team_r, "df": df, "fill": float(first.get("unit_fill_rate", float("nan")))}


def run_paired(
    config: dict,
    policies: dict[str, ActionFn],
    seeds: Sequence[int],
    info_sharing: str = "local",
    metric_keys: Sequence[str] = ("cost", "df"),
    **env_kwargs,
) -> dict:
    """Her politikayı aynı tohumlarla çalıştırır ve sonuçları tohum sırasıyla saklar."""
    seeds = list(seeds)
    results: dict[str, dict[str, np.ndarray]] = {}
    for name, fn in policies.items():
        buf: dict[str, list] = {k: [] for k in metric_keys}
        for seed in seeds:
            m = rollout(config, fn, seed, info_sharing=info_sharing, **env_kwargs)
            for k in metric_keys:
                buf[k].append(m[k])
        results[name] = {k: np.asarray(v, dtype=float) for k, v in buf.items()}
    return results


def select_metric(results: dict, metric: str) -> dict:
    """Seçilen ölçünün değerlerini politikalara göre ayırır."""
    try:
        return {name: metrics[metric] for name, metrics in results.items()}
    except KeyError as e:
        raise KeyError(f"'{metric}' ölçüsü bulunamadı. Kullanılabilir ölçüler: "
                       f"{sorted(next(iter(results.values())).keys())}") from e
