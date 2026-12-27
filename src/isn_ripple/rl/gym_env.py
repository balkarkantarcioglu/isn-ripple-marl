"""Merkezi ajanın tedarik ağı simülasyonunda karar vermesi için Gymnasium ortamını kurar."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import simpy
from gymnasium import spaces

from ..simulation.env import _normalize_keys, decision_settings, make_metrics
from ..topology.network import build_isn, g9_options, model_options
from .g9_common import (  # noqa: F401
    _ACTIONS,
    MECH_CODE,
    action_table,
    arrival_budget_obs,
    has_budget,
    transit_buckets,
    transit_slots,
)


class IsnGymEnv(gym.Env):
    """Merkezi ajan tüm firmalar için tek bir eylem veya her firma için ayrı bir eylem seçer."""

    metadata = {"render_modes": []}

    def __init__(self, config, *, disrupt_active=True, seed=0, step_days=None,
                 phase_feature=None, episode_seed_stream=None, tta=None):
        super().__init__()
        self.config = _normalize_keys(config)
        self._g9 = g9_options(self.config)
        self._act = action_table(self.config)
        self.tta = self._g9["uyum_suresi"] if tta is None else int(tta)
        self._episode_rng = (np.random.default_rng(int(episode_seed_stream))
                             if episode_seed_stream is not None else None)
        self.episode_seeds: list[int] = []
        self.disrupt_active = disrupt_active
        _k = decision_settings(self.config)
        self.step_days = _k["step_days"] if step_days is None else int(step_days)
        self.phase_feature = _k["phase_feature"] if phase_feature is None else bool(phase_feature)
        self.demand_period = int(self.config["talep"]["demand_period_days"])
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
        n = self.config["topoloji"]["n_firms"]
        self.n_firms = n
        self._sup_slots, self._col_slots = transit_slots(self.config)
        self._budget_obs = has_budget(self.config)
        extra = ((n * (self._sup_slots + self._col_slots) + (1 if self._budget_obs else 0))
                 if self._g9["yoldaki"] else 0)
        self._arr_budget_obs = bool(self._g9["butce_varis"] and self._budget_obs)
        extra += 2 if self._arr_budget_obs else 0
        _n_obs = 2 * n + 3 + (2 if self.phase_feature else 0) + extra
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(_n_obs,), dtype=np.float32)
        if self._g9["merkezi_eylem"] == "firma_basina":
            self.action_space = spaces.MultiDiscrete([len(self._act)] * n)
        else:
            self.action_space = spaces.Discrete(len(self._act))
        self._seed = seed

    def reset(self, *, seed=None, options=None):
        if seed is not None and not (self._episode_rng is not None
                                     and self._g9["ilk_bolum"] == "akistan"):
            self._seed = seed
        elif self._episode_rng is not None:
            from .pettingzoo_env import draw_episode_seed
            self._seed = draw_episode_seed(self._episode_rng)
        if self._episode_rng is not None:
            self.episode_seeds.append(int(self._seed))
        super().reset(seed=self._seed)
        self.env = simpy.Environment()
        self.metrics = make_metrics(self.config)
        self.network = build_isn(self.env, self.config, self.metrics,
                                 disrupt_active=self.disrupt_active, collaboration_active=True,
                                 tta=self.tta, collab_manual=True, seed=self._seed)
        self.t = 0
        self._prev_lost = 0
        self._prev_sub_units = 0
        return self._obs(), {}

    def decode(self, action) -> list[str]:
        """Merkezi ajanın kararını her firmanın uygulayacağı mekanizmaya dönüştürür."""
        if self._g9["merkezi_eylem"] == "firma_basina":
            a = np.asarray(action).reshape(-1)
            return [self._act[int(x)] for x in a]
        return [self._act[int(np.asarray(action).reshape(-1)[0])]] * self.n_firms

    def mech_codes(self, action) -> list[int]:
        """Her firmanın eylemini ortak kayıt koduna dönüştürür."""
        return [MECH_CODE[m] for m in self.decode(action)]

    def can_act(self) -> bool:
        """Kesintiye ve varsa uyum süresine göre ajanın karar verip veremeyeceğini belirler."""
        if not self.network.supplier.is_disrupted:
            return False
        if self._g9["uyum_herkese"] and self.tta > 0:
            return self.network.collaboration._window_open()
        return True

    def step(self, action):
        mechs = self.decode(action)
        if self.can_act():
            for f, mechanism in zip(self.network.factories, mechs):
                self.network.collaboration.adapt_firm(f.factory_id, mechanism)
        self.t = min(self.t + self.step_days, self.horizon)
        self.env.run(until=self.t)
        reward = -self._period_cost()
        terminated = self.t >= self.horizon
        return self._obs(), reward, terminated, False, {
            "demand_fulfillment": self._df(),
            "unit_fill_rate": self.metrics.unit_fill_rate,
        }

    def _days_since(self):
        """Ayara göre kesintinin planlanan veya gerçekleşen başlangıcından bu yana geçen gün sayısını verir."""
        if self._window_start == "gercek":
            since = self.network.supplier.disrupted_since
            return 0.0 if since is None else max(0.0, self.t - since)
        return max(0.0, self.t - self.disrupt_start)

    def _obs(self):
        flat = []
        for f in self.network.factories:
            flat += [float(f.m1_inventory), float(f.p_inventory)]
        disrupted = 1.0 if self.network.supplier.is_disrupted else 0.0
        days_since = self._days_since()
        flat += [disrupted, days_since, self.t / self.horizon]
        if self.phase_feature:
            ang = 2.0 * np.pi * (self.t % self.demand_period) / self.demand_period
            flat += [float(np.sin(ang)), float(np.cos(ang))]
        if self._g9["yoldaki"]:
            now = float(self.env.now)
            for i in range(self.n_firms):
                flat += transit_buckets(self.network.supplier.in_transit.get(i, []), now, self._sup_slots)
                flat += transit_buckets(self.network.collaboration.in_transit.get(i, []), now,
                                        self._col_slots)
            if self._budget_obs:
                flat.append(float(self.network.collaboration.sub_remaining))
        if self._arr_budget_obs:
            flat += arrival_budget_obs(self.network.collaboration, float(self.env.now))
        return np.array(flat, dtype=np.float32)

    def _period_cost(self):
        inventory = sum(f.m1_inventory + f.p_inventory for f in self.network.factories)
        cost = inventory * self.cost_hold * self.step_days
        lost_now = self.metrics.lost_penalty_count
        cost += (lost_now - self._prev_lost) * self.cost_lost
        self._prev_lost = lost_now
        if self.sub_premium_on and self.network.collaboration is not None:
            sub_now = self.network.collaboration.substitute_units
            cost += (sub_now - self._prev_sub_units) * self.cost_sub
            self._prev_sub_units = sub_now
        if self.viability_on:
            starved = sum(1 for f in self.network.factories
                          if f.p_inventory == 0 and f.m1_inventory == 0)
            cost += starved * self.viability_w * self.step_days
        return cost

    def _df(self):
        return sum(1 for d in self.metrics.deliveries if d.on_time and d.full)
