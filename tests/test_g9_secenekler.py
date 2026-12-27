"""g9 deneyinde eylem kümesini, varış takvimini, uyum süresini ve ilk bölümün tohumunu sınar.
Merkezi ajan her firma için ayrı ayrı bekleme veya ikame kararı verir.
"""

import copy
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

pytest.importorskip("pettingzoo")
RC = pytest.importorskip("run_campaign")

from isn_ripple.rl.gym_env import IsnGymEnv  # noqa: E402
from isn_ripple.rl.pettingzoo_env import EPISODE_SEED_LO, IsnParallelEnv  # noqa: E402
from isn_ripple.topology.network import g9_options  # noqa: E402

G8 = ROOT / "configs" / "campaign" / "g8.yaml"
G9 = ROOT / "configs" / "campaign" / "g9.yaml"


def _cfg(spec_path, scen="det", **over):
    spec = RC.load_spec(str(spec_path))
    sc = next(s for s in spec["scenarios"] if s["key"] == scen)
    cfg = RC.scenario_config(spec, sc)
    for k, v in over.items():
        RC._set_dotted(cfg, k.replace("__", "."), v)
    return cfg


def _run_parallel(cfg, fn, seed=0):
    return RC._episode_parallel(copy.deepcopy(cfg), fn, seed, "local", True)


def test_varsayilanlar_eski_davranis():
    assert g9_options(_cfg(G8)) == {"eylem_kumesi": "dort", "merkezi_eylem": "ortak",
                                    "uyum_herkese": False, "yoldaki": False, "butce_varis": False,
                                    "ilk_bolum": "egitim_tohumu", "uyum_suresi": 0}


@pytest.mark.parametrize("key,val", [("karar.eylem_kumesi", "uc"), ("karar.merkezi_eylem", "biri"),
                                     ("karar.uyum_herkese", "evet"), ("gozlem.yoldaki", 1),
                                     ("stokastisite.ilk_bolum", "rastgele"), ("tta.uyum_suresi", -1),
                                     ("tta.uyum_suresi", 2.5)])
def test_gecersiz_deger_reddedilir(key, val):
    cfg = _cfg(G8)
    RC._set_dotted(cfg, key, val)
    with pytest.raises(ValueError):
        g9_options(cfg)


def test_varsayilan_uzaylar_ve_boyutlar():
    cfg = _cfg(G8)
    pz = IsnParallelEnv(cfg)
    assert pz.action_space("firm_0").n == 4 and pz.tta == 0
    assert pz.observation_space("firm_0").shape == (8,)
    assert IsnParallelEnv(cfg, info_sharing="shared").observation_space("firm_0").shape == (10,)
    g = IsnGymEnv(cfg)
    assert g.action_space.n == 4 and g.observation_space.shape == (11,)


def test_varsayilanda_ilk_bolum_egitim_tohumu():
    env = IsnGymEnv(_cfg(G8, "emp"), seed=5, episode_seed_stream=123)
    env.reset(seed=5)
    assert env.episode_seeds[0] == 5


@pytest.fixture(scope="module")
def g9det():
    return _cfg(G9)


def test_g9_uzaylar_ve_boyutlar(g9det):
    from gymnasium import spaces
    pz = IsnParallelEnv(g9det)
    assert pz.action_space("firm_0").n == 2
    # Yerel gözleme tedarik için altı, iş birliği için beş varış aralığı eklenir.
    assert pz.observation_space("firm_0").shape == (19,)
    g = IsnGymEnv(g9det)
    assert isinstance(g.action_space, spaces.MultiDiscrete) and list(g.action_space.nvec) == [2, 2, 2]
    assert g.observation_space.shape == (11 + 3 * 11,)
    hard = _cfg(G9, "hard1")
    assert IsnParallelEnv(hard).observation_space("firm_0").shape == (20,)
    assert IsnGymEnv(hard).observation_space.shape == (45,)


def test_g9_ilk_bolum_akistan(g9det):
    env = IsnGymEnv(_cfg(G9, "emp"), seed=5, episode_seed_stream=123)
    env.reset(seed=5)
    env.reset()
    assert all(s >= EPISODE_SEED_LO for s in env.episode_seeds)
    # Değerlendirmede ortam kendisine verilen tohumu kullanır.
    ev = IsnGymEnv(_cfg(G9, "emp"), seed=7)
    ev.reset(seed=7)
    assert ev._seed == 7


def test_g9_kural_pinleri(g9det):
    from isn_ripple.eval.crn_runner import greedy_substitute_policy, noop_policy
    assert _run_parallel(g9det, noop_policy)["cost"] == pytest.approx(2634.0, abs=1e-6)
    assert _run_parallel(g9det, greedy_substitute_policy)["cost"] == pytest.approx(2364.0, abs=1e-6)
    b1 = RC._episode_parallel(copy.deepcopy(g9det), lambda o, e: {a: 0 for a in e.agents}, 0, "local", False)
    assert b1["cost"] == pytest.approx(2322.6, abs=1e-6)


def test_g9_merkezi_firma_basina(g9det):
    hep_ikame = RC._episode_gym(copy.deepcopy(g9det), lambda o: np.array([1, 1, 1]), 0)
    hep_bekle = RC._episode_gym(copy.deepcopy(g9det), lambda o: np.array([0, 0, 0]), 0)
    assert hep_ikame["cost"] == pytest.approx(2364.0, abs=1e-6)
    assert hep_bekle["cost"] == pytest.approx(2634.0, abs=1e-6)
    assert {c for row in hep_ikame["acts"] for c in row} == {3}
    tek = RC._episode_gym(copy.deepcopy(g9det), lambda o: np.array([1, 0, 0]), 0)
    assert 2364.0 < tek["cost"] < 2634.0


def test_g9_dp_rl_ortamda_birebir(g9det):
    from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
    res = solve_dp_rl_space(g9det)
    e = drive_env(res, g9det, seed=0)
    assert not e["state_mismatches"]
    assert e["total_cost"] == pytest.approx(1718.4, abs=1e-6)


def test_varis_takvimi_tutarli():
    cfg = _cfg(G9, "emp")
    from isn_ripple.eval.crn_runner import greedy_substitute_policy
    for seed in (0, 1, 2):
        env = IsnParallelEnv(copy.deepcopy(cfg), seed=seed)
        obs, _ = env.reset(seed=seed)
        ns, nc = env._sup_slots, env._col_slots
        while env.agents:
            for i, a in enumerate(env.agents):
                f = env.network.factories[i]
                o = obs[a]
                assert o[8 + ns:8 + ns + nc].sum() == pytest.approx(f.pending_collab)
                assert o[8:8 + ns].sum() == pytest.approx(f.pending_m1_orders)
            obs, *_ = env.step(greedy_substitute_policy(obs, env))


def test_uyum_suresi_herkese():
    cfg = _cfg(G9, "emp", tta__uyum_suresi=28)
    from isn_ripple.eval.crn_runner import greedy_substitute_policy
    env = IsnParallelEnv(copy.deepcopy(cfg), seed=0)
    assert env.tta == 28
    obs, _ = env.reset(seed=0)
    while env.agents and env.t < 58 + 28:
        assert env.network.collaboration.substitute_units == 0
        obs, *_ = env.step(greedy_substitute_policy(obs, env))
    old = _cfg(G9, "emp", tta__uyum_suresi=28, karar__uyum_herkese=False)
    env = IsnParallelEnv(copy.deepcopy(old), seed=0)
    obs, _ = env.reset(seed=0)
    while env.agents and env.t < 58 + 28:
        obs, *_ = env.step(greedy_substitute_policy(obs, env))
    assert env.network.collaboration.substitute_units > 0


@pytest.mark.parametrize("tta", [14, 28])
def test_uyum_suresi_dp_rl_ortamda_birebir(tta):
    from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
    cfg = _cfg(G9, "emp", tta__uyum_suresi=tta)
    res = solve_dp_rl_space(cfg)
    assert res.spec.tta == tta and res.spec.uyum_herkese
    for seed in (0, 1):
        e = drive_env(res, cfg, seed=seed)
        assert not e["state_mismatches"]
        assert e["total_cost"] > 0


def test_uyum_suresi_planlayiciyi_reddeder():
    spec = RC.load_spec(str(G9))
    job = RC.Job("exact", 7, "tta28", "oracle", 0, "exact/tta28/oracle_c000.parquet")
    with pytest.raises(ValueError, match="uyum"):
        RC.run_exact(spec, job)


def test_esik_uclari_kural_satirlarini_verir(g9det):
    assert _run_parallel(g9det, RC._esik_policy("ikame", "hep"))["cost"] == pytest.approx(2364.0, abs=1e-6)
    assert _run_parallel(g9det, RC._esik_policy("hiyerarsi", "hep"))["cost"] == pytest.approx(2322.6, abs=1e-6)
    assert _run_parallel(g9det, RC._esik_policy("ikame", 2))["cost"] == pytest.approx(1815.6, abs=1e-6)
    assert _run_parallel(g9det, RC._esik_policy("hiyerarsi", 2))["cost"] == pytest.approx(1788.6, abs=1e-6)


def test_ayar_tohumlari_ayrik():
    spec = RC.load_spec(str(G9))
    tun = set(spec["tuning_seeds"])
    assert len(tun) == 100 and min(tun) == 500_000
    for sc in spec["scenarios"]:
        assert not tun & set(sc["eval_seeds"])
    assert max(tun) < EPISODE_SEED_LO


def test_g9_kampanya_plani():
    spec = RC.load_spec(str(G9))
    jobs, deps = RC.build_jobs(spec)
    keys = {j.key for j in jobs}
    assert "ref:emp:B5_esik_ikame:-1" in keys and "ref:tta28:B6_esik_hiyerarsi:-1" in keys
    tta_exact = {j.policy for j in jobs if j.kind == "exact" and j.scen in ("tta14", "tta28")}
    assert tta_exact == {"dp_rl"}
    assert sum(1 for j in jobs if j.kind == "train" and j.scen == "tta14") == 4 * 100
    assert sum(1 for j in jobs if j.kind == "train" and j.scen == "det_tta28") == 4 * 30
    assert {j.policy for j in jobs if j.kind == "exact" and j.scen == "det_tta14"} == {"dp_rl"}
