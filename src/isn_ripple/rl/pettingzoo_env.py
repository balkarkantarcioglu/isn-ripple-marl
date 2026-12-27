"""Her firmanın ayrı bir ajanla temsil edildiği paralel PettingZoo ortamını kurar."""

from __future__ import annotations

import functools

import numpy as np
import simpy
from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..simulation.env import _normalize_keys, decision_settings, make_metrics
from ..topology.network import build_isn, g9_options, model_options
from .g9_common import (  # noqa: F401
    _ACTIONS,
    _ACTIONS_BEKLE_IKAME,
    MECH_CODE,
    action_table,
    arrival_budget_obs,
    has_budget,
    transit_buckets,
    transit_slots,
)

EPISODE_SEED_LO, EPISODE_SEED_HI = 1_000_000, 2**31 - 1


def draw_episode_seed(rng) -> int:
    return int(rng.integers(EPISODE_SEED_LO, EPISODE_SEED_HI))


class IsnParallelEnv(ParallelEnv):
    """Firma kararlarını aynı adımda uygular ve takım maliyetinden ajan ödüllerini hesaplar."""

    metadata = {"name": "isn_ripple_parallel_v0"}

    def __init__(self, config, *, disrupt_active=True, info_sharing="local",
                 reward_mode="shared", step_days=None, seed=0, collab_manual=True, tta=None,
                 phase_feature=None, episode_seed_stream=None):
        self.config = _normalize_keys(config)
        self._g9 = g9_options(self.config)
        self._act = action_table(self.config)
        self._episode_rng = (np.random.default_rng(int(episode_seed_stream))
                             if episode_seed_stream is not None else None)
        self.episode_seeds: list[int] = []
        self.disrupt_active = disrupt_active
        self.info_sharing = info_sharing
        self.reward_mode = reward_mode
        _k = decision_settings(self.config)
        self.step_days = _k["step_days"] if step_days is None else int(step_days)
        self.phase_feature = _k["phase_feature"] if phase_feature is None else bool(phase_feature)
        self.demand_period = int(self.config["talep"]["demand_period_days"])
        self.collab_manual = collab_manual
        self.tta = self._g9["uyum_suresi"] if tta is None else int(tta)
        self._seed = seed
        self.render_mode = None
        n = self.config["topoloji"]["n_firms"]
        self.possible_agents = [f"firm_{i}" for i in range(n)]
        self.horizon = self.config["simulasyon"]["sim_horizon_days"]
        self.disrupt_start = self.config["disrupsiyon"]["disrupt_start_day"]
        self._window_start = model_options(self.config)["pencere_baslangici"]
        cost = self.config["maliyet"]
        self.cost_hold = cost["cost_holding_per_unit_day"]
        self.cost_lost = cost["cost_lost_sale_per_unit"]
        self.cost_sub = cost.get("cost_substitute_premium", 1.2)
        od = self.config.get("odul", {})
        self.sub_premium_on = od.get("substitute_premium_enabled", True)
        self.viability_on = od.get("viability_enabled", False)
        self.viability_w = od.get("viability_weight", 0.0)
        self._sup_slots, self._col_slots = transit_slots(self.config)
        self._budget_obs = has_budget(self.config)
        extra = ((self._sup_slots + self._col_slots + (1 if self._budget_obs else 0))
                 if self._g9["yoldaki"] else 0)
        self._arr_budget_obs = bool(self._g9["butce_varis"] and self._budget_obs)
        extra += 2 if self._arr_budget_obs else 0
        self._obs_dim = (6 + (n - 1 if info_sharing == "shared" else 0)
                         + (2 if self.phase_feature else 0) + extra)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(-np.inf, np.inf, shape=(self._obs_dim,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(len(self._act))

    def code_for(self, mechanism: str) -> int:
        """Mekanizmanın seçili eylem kümesindeki sıra numarasını verir."""
        for k, v in self._act.items():
            if v == mechanism:
                return k
        raise KeyError(f"{mechanism!r} bu eylem kümesinde yok: {self._act}")

    def mech_code(self, action) -> int:
        """Eylemin sıra numarasını ortak kayıt koduna dönüştürür."""
        return MECH_CODE[self._act[int(action)]]

    def can_act(self) -> bool:
        """Kesintiye ve varsa uyum süresine göre ajanların karar verip veremeyeceğini belirler."""
        if not self.network.supplier.is_disrupted:
            return False
        if self._g9["uyum_herkese"] and self.tta > 0:
            return self.network.collaboration._window_open()
        return True

    def reset(self, seed=None, options=None):
        if seed is not None and not (self._episode_rng is not None
                                     and self._g9["ilk_bolum"] == "akistan"):
            self._seed = seed
        elif self._episode_rng is not None:
            self._seed = draw_episode_seed(self._episode_rng)
        if self._episode_rng is not None:
            self.episode_seeds.append(int(self._seed))
        self.agents = list(self.possible_agents)
        self.env = simpy.Environment()
        self.metrics = make_metrics(self.config)
        self.network = build_isn(self.env, self.config, self.metrics,
                                 disrupt_active=self.disrupt_active, collaboration_active=True,
                                 tta=self.tta, collab_manual=self.collab_manual, seed=self._seed)
        self.t = 0
        self._prev_lost = 0
        self._prev_sub = 0
        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        return obs, {a: {} for a in self.agents}

    def step(self, actions):
        if self.can_act():
            for i, a in enumerate(self.agents):
                self.network.collaboration.adapt_firm(i, self._act[int(actions[a])])
        self.t = min(self.t + self.step_days, self.horizon)
        self.env.run(until=self.t)
        team_cost = self._period_cost()
        terminated = self.t >= self.horizon
        if self.reward_mode == "shared":
            rewards = {a: -team_cost for a in self.agents}
        else:
            # `local` seçeneği takım maliyetini ajanlara eşit böler.
            rewards = {a: -team_cost / len(self.agents) for a in self.agents}
        obs = {a: self._obs(i) for i, a in enumerate(self.agents)}
        terms = {a: terminated for a in self.agents}
        truncs = {a: False for a in self.agents}
        infos = {a: {"demand_fulfillment": self._df(),
                     "unit_fill_rate": self.metrics.unit_fill_rate} for a in self.agents}
        if terminated:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def _days_since(self):
        """Ayara göre kesintinin planlanan veya gerçekleşen başlangıcından bu yana geçen gün sayısını verir."""
        if self._window_start == "gercek":
            since = self.network.supplier.disrupted_since
            return 0.0 if since is None else max(0.0, self.t - since)
        return max(0.0, self.t - self.disrupt_start)

    def _obs(self, i):
        f = self.network.factories[i]
        v = [float(f.m1_inventory), float(f.p_inventory), float(f.pending_collab),
             1.0 if self.network.supplier.is_disrupted else 0.0,
             self._days_since(), self.t / self.horizon]
        if self.info_sharing == "shared":
            v += [float(self.network.factories[j].m1_inventory)
                  for j in range(len(self.possible_agents)) if j != i]
        if self.phase_feature:
            ang = 2.0 * np.pi * (self.t % self.demand_period) / self.demand_period
            v += [float(np.sin(ang)), float(np.cos(ang))]
        if self._g9["yoldaki"]:
            v += self._transit_obs(i)
        if self._arr_budget_obs:
            v += arrival_budget_obs(self.network.collaboration, float(self.env.now))
        return np.array(v, dtype=np.float32)

    def _transit_obs(self, i):
        """Yoldaki miktarları varış gününe göre gruplar ve ayar açıksa kalan ikame kapasitesini ekler."""
        now = float(self.env.now)
        sup = self.network.supplier.in_transit.get(i, [])
        col = self.network.collaboration.in_transit.get(i, [])
        v = transit_buckets(sup, now, self._sup_slots) + transit_buckets(col, now, self._col_slots)
        if self._budget_obs:
            v.append(float(self.network.collaboration.sub_remaining))
        return v

    def _period_cost(self):
        inv = sum(f.m1_inventory + f.p_inventory for f in self.network.factories)
        cost = inv * self.cost_hold * self.step_days
        lost = self.metrics.lost_penalty_count
        cost += (lost - self._prev_lost) * self.cost_lost
        self._prev_lost = lost
        if self.sub_premium_on:
            sub = self.network.collaboration.substitute_units
            cost += (sub - self._prev_sub) * self.cost_sub
            self._prev_sub = sub
        if self.viability_on:
            starved = sum(1 for f in self.network.factories
                          if f.p_inventory == 0 and f.m1_inventory == 0)
            cost += starved * self.viability_w * self.step_days
        return cost

    def _df(self):
        return sum(1 for d in self.metrics.deliveries if d.on_time and d.full)
