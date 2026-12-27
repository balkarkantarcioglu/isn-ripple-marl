"""Paylaşım öncelikli kuralın maliyetini öğrenen politikalarla aynı ortamda ölçer."""

from __future__ import annotations

WAIT_ACTION = 0


def rollout_b1(
    config: dict,
    seed: int = 0,
    *,
    tta: int = 0,
    disrupt_active: bool = True,
    info_sharing: str = "local",
) -> dict:
    """Paylaşım öncelikli kuralı uygular ve ortamın hesapladığı maliyeti verir."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    from .time_to_exit_viability import factory_totals

    env = IsnParallelEnv(config, disrupt_active=disrupt_active, info_sharing=info_sharing,
                         seed=seed, collab_manual=False, tta=tta)
    obs, _ = env.reset(seed=seed)

    times = [float(env.t)]
    inv = {node: [val] for node, val in factory_totals(env.network).items()}
    disrupted = [bool(env.network.supplier.is_disrupted)]

    team_r, done, info = 0.0, False, {}
    while not done:
        actions = {a: WAIT_ACTION for a in env.agents}
        obs, rew, terms, _truncs, info = env.step(actions)
        team_r += float(next(iter(rew.values())))
        times.append(float(env.t))
        for node, val in factory_totals(env.network).items():
            inv[node].append(val)
        disrupted.append(bool(env.network.supplier.is_disrupted))
        done = (not env.agents) or all(terms.values())

    df = float(next(iter(info.values()))["demand_fulfillment"]) if info else float("nan")
    return {"cost": -team_r, "df": df, "times": times, "inv": inv,
            "disrupted": disrupted, "horizon": float(env.horizon)}


def b1_action_fn(obs, env):
    """Ajanlara bekleme kararı verir. Paylaşım öncelikli kuralın çalışması için `collab_manual=False` gerekir."""
    return {a: WAIT_ACTION for a in env.agents}
