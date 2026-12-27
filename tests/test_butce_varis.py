"""Varış döneminde kalan ikame kapasitesinin gözleme ve teslimat tahminine etkisini sınar.
Kapasite sınırlıysa `gozlem.butce_varis` gözleme kalan kapasiteyi ve varış gününün dönem içindeki yerini ekler.
"""

import copy

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from experiments.run_campaign import load_spec, scenario_config  # noqa: E402
from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402

SPEC = "configs/campaign/g10.yaml"


def _cfg(key, on):
    spec = load_spec(SPEC)
    sc = next(s for s in spec["scenarios"] if s["key"] == key)
    cfg = copy.deepcopy(scenario_config(spec, sc))
    if on:
        cfg.setdefault("gozlem", {})["butce_varis"] = True
    return cfg


def _env(cfg, seed=3):
    env = IsnParallelEnv(cfg, info_sharing="local")
    env.reset(seed=seed)
    return env


def test_kapali_iken_gozlem_degismez():
    yok, kapali = _cfg("hard2", False), _cfg("hard2", False)
    kapali.setdefault("gozlem", {})["butce_varis"] = False
    a, b = _env(yok), _env(kapali)
    assert a.observation_space(a.possible_agents[0]).shape == b.observation_space(b.possible_agents[0]).shape


def test_acik_iken_iki_ek_boyut_yalniz_kit_butcede():
    off, on = _env(_cfg("hard2", False)), _env(_cfg("hard2", True))
    ag = off.possible_agents[0]
    assert on.observation_space(ag).shape[0] == off.observation_space(ag).shape[0] + 2
    e_off, e_on = _env(_cfg("emp", False)), _env(_cfg("emp", True))
    assert e_on.observation_space(ag).shape == e_off.observation_space(ag).shape


@pytest.mark.parametrize("key,seed", [("hard1", 1), ("hard2", 3), ("hard3", 7)])
def test_tek_istekte_teslim_ongoruye_esit(key, seed):
    cfg = _cfg(key, True)
    env = IsnParallelEnv(cfg, info_sharing="local")
    obs, _ = env.reset(seed=seed)
    collab = env.network.collaboration
    per = int(collab.sub_reset_period)
    log = []  # Her kayıt firmayı, varış gününü ve teslim edilen miktarı içerir.
    collab.on_transfer = lambda ev: log.append((ev["to"], ev["day"], ev["substitute_qty"]))
    sub = env.code_for("substitute")
    wait = env.code_for("wait")
    rng = np.random.default_rng(seed)
    requests = []  # Her kayıt firmayı, talep gününü, istenen miktarı ve tahmini içerir.
    done = False
    while not done:
        acts = {}
        for i, ag in enumerate(env.agents):
            f = env.network.factories[i]
            want = (env.can_act() and rng.random() < 0.5
                    and f.m1_inventory + f.pending_collab <= f.s)
            acts[ag] = sub if want else wait
            if want:
                fc = float(obs[ag][-2])
                requests.append((i, float(env.env.now), f.S - (f.m1_inventory + f.pending_collab), fc))
        obs, _, term, trunc, _ = env.step(acts)
        done = all(term.values()) or all(trunc.values()) or not env.agents
    lt = float(collab.lt_ff)
    pidx = lambda d: int(np.ceil(d / per - 1e-9)) - 1  # noqa: E731
    checked = 0
    for i, t0, q, fc in requests:
        arr = t0 + lt
        others = [r for r in requests if r is not None and pidx(r[1] + lt) == pidx(arr)
                  and (r[1], r[0]) != (t0, i) and (r[1] > t0 or (r[1] == t0 and r[0] < i))]
        if others or arr >= float(env.horizon):
            continue
        got = [d for (f, day, d) in log if f == i and abs(day - arr) < 1e-6]
        assert len(got) == 1
        assert got[0] == pytest.approx(min(q, fc)), (i, t0, q, fc, got)
        checked += 1
    assert checked > 0
