"""Deney planını, tohum akışını ve sonuçların kaydını sınar.
Her eğitim bölümünün tohumu ayrı çekilir. Politikalar aynı değerlendirme tohumlarıyla karşılaştırılır.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import run_campaign as rc  # noqa: E402

SPEC = ROOT / "configs" / "campaign" / "g7.yaml"


def _daily_cfg(mode="empirical"):
    cfg = yaml.safe_load((ROOT / "configs" / "baseline_daily.yaml").read_text(encoding="utf-8"))
    cfg["stochasticity"] = mode
    return cfg


def test_episode_seed_stream_draws_fresh_seeds_and_is_disjoint_from_eval_range():
    from isn_ripple.rl.pettingzoo_env import EPISODE_SEED_LO, IsnParallelEnv
    env = IsnParallelEnv(_daily_cfg(), seed=0, episode_seed_stream=123)
    for _ in range(5):
        env.reset()
    assert len(set(env.episode_seeds)) == 5
    assert min(env.episode_seeds) >= EPISODE_SEED_LO >= 1_000
    env2 = IsnParallelEnv(_daily_cfg(), seed=0, episode_seed_stream=123)
    for _ in range(5):
        env2.reset()
    assert env2.episode_seeds == env.episode_seeds
    # Doğrudan verilen tohum yalnızca o bölüm için geçerlidir.
    env.reset(seed=7)
    assert env._seed == 7


def test_default_env_keeps_same_seed_across_resets():
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(_daily_cfg(), seed=3)
    env.reset(); env.reset()
    assert env._seed == 3 and env.episode_seeds == []


def test_gym_env_episode_seed_stream():
    from isn_ripple.rl.gym_env import IsnGymEnv
    env = IsnGymEnv(_daily_cfg(), seed=0, episode_seed_stream=5)
    env.reset(); env.reset(); env.reset()
    assert len(set(env.episode_seeds)) == 3
    env0 = IsnGymEnv(_daily_cfg(), seed=0)
    env0.reset(); env0.reset()
    assert env0._seed == 0


def test_build_jobs_dependencies_and_train_n():
    spec = rc.load_spec(str(SPEC))
    jobs, deps = rc.build_jobs(spec)
    keys = {j.key for j in jobs}
    assert len(keys) == len(jobs), "Her işin anahtarı benzersiz olmalı."
    for ev_key, tr_key in deps.items():
        assert tr_key in keys, f"Planda {ev_key} için şu iş eksik: {tr_key}"
    n_train = {sc: sum(1 for j in jobs if j.kind == "train" and j.scen == sc)
               for sc in ("emp", "lam0", "det")}
    assert n_train["emp"] == 4 * 100 and n_train["lam0"] == 4 * 30 and n_train["det"] == 4 * 30
    first_train = next(j for j in jobs if j.kind == "train")
    assert first_train.phase == 1 and first_train.scen == "emp"
    sh = [j for j in jobs if j.kind == "shift"]
    assert sh and all(j.phase == 6 for j in sh)
    assert all(deps[j.key].startswith("train:emp:") for j in sh if j.seed >= 0)


def test_smoke_override_shrinks_plan(tmp_path):
    spec = rc.load_spec(str(SPEC), argparse.Namespace(smoke=True, out_root=str(tmp_path)))
    assert spec["timesteps"] == 3000 and len(spec["train_seeds"]) == 2
    assert all(len(sc["eval_seeds"]) <= 4 for sc in spec["scenarios"])
    assert spec["_out"] == tmp_path


def test_scenario_config_overrides_and_hard_budget():
    spec = rc.load_spec(str(SPEC))
    lam0 = next(s for s in spec["scenarios"] if s["key"] == "lam0")
    assert rc.scenario_config(spec, lam0)["odul"]["viability_weight"] == 0.0
    hard1 = next(s for s in spec["scenarios"] if s["key"] == "hard1")
    cfg = rc.scenario_config(spec, hard1)
    assert cfg["uretim"]["substitute_capacity_per_period"] == 1
    assert cfg["stokastisite"]["demand_quantity_dist"] == "empirical"
    emp = next(s for s in spec["scenarios"] if s["key"] == "emp")
    assert rc.scenario_config(spec, emp)["uretim"].get("substitute_capacity_per_period") is None


@pytest.fixture(scope="module")
def det_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("g7det")
    spec = rc.load_spec(str(SPEC), argparse.Namespace(
        smoke=False, timesteps=600, train_n=1, eval_n=None, out_root=str(out),
        phases=None, scenarios=["det"]))
    for ref in spec["reference_policies"]:
        rc.run_eval(spec, rc.Job("ref", 5, "det", ref, -1, f"eval/det/{ref}.parquet"))
    for kind in ("oracle", "dp_serbest", "dp_rl"):
        rc.run_exact(spec, rc.Job("exact", 5, "det", kind, 0, f"exact/det/{kind}_c000.parquet"))
    rc.run_train(spec, rc.Job("train", 5, "det", "MAPPO_ctde", 0, "train/det/MAPPO_ctde_s0.json"))
    rc.run_eval(spec, rc.Job("eval", 5, "det", "MAPPO_ctde", 0, "eval/det/MAPPO_ctde_s0.parquet"))
    return spec, out


def _cost(out, rel):
    return float(pd.read_parquet(out / rel)["cost"].iloc[0])


def test_det_reference_pins(det_run):
    _, out = det_run
    assert _cost(out, "eval/det/B0_noop.parquet") == pytest.approx(2634.0, abs=0.05)
    assert _cost(out, "eval/det/B1_kural.parquet") == pytest.approx(2360.4, abs=0.05)
    assert _cost(out, "eval/det/B2_greedy_substitute.parquet") == pytest.approx(2364.0, abs=0.05)


def test_det_exact_pins(det_run):
    _, out = det_run
    assert _cost(out, "exact/det/oracle_c000.parquet") == pytest.approx(689.4, abs=0.05)
    assert _cost(out, "exact/det/dp_serbest_c000.parquet") == pytest.approx(689.4, abs=0.05)
    assert _cost(out, "exact/det/dp_rl_c000.parquet") == pytest.approx(1718.4, abs=0.05)


def test_train_eval_artifacts_and_idempotence(det_run):
    spec, out = det_run
    assert (out / "ckpt/det/MAPPO_ctde_s0.pt").exists()
    tr = np.load(out / "train/det/MAPPO_ctde_s0.npz")
    assert tr["curve"].size > 0
    ev = pd.read_parquet(out / "eval/det/MAPPO_ctde_s0.parquet")
    for col in ("cost", "df", "fill", "tau_k0.5", "tau_k1", "tau_k2", "n_sub", "p_eff", "eval_seed"):
        assert col in ev.columns
    assert len(ev) == 1 and ev["eval_seed"].iloc[0] == 0
    traj = np.load(out / "traj/det/MAPPO_ctde_s0.npz")
    assert traj["m1"].shape == (1, 121, 3) and traj["acts"].shape == (1, 120, 3)
    assert int(traj["step_days"]) == 1
    job = rc.Job("train", 5, "det", "MAPPO_ctde", 0, "train/det/MAPPO_ctde_s0.json")
    assert rc.job_done(spec, job)


def test_sabit_aksiyon_eval_matches_reference(det_run):
    """İki ortamda bekleme ve koşulsuz ikame sonuçlarını referans değerlerle karşılaştırır."""
    spec, out = det_run
    sc = next(s for s in spec["scenarios"] if s["key"] == "det")
    cfg = rc.scenario_config(spec, sc)
    ep = rc._episode_parallel(cfg, lambda obs, env: {a: rc.SUBSTITUTE for a in env.agents}, 0, "local", True)
    assert ep["cost"] == pytest.approx(2364.0, abs=0.05) and ep["df"] == 114
    ep0 = rc._episode_gym(cfg, lambda obs: rc.WAIT, 0)
    assert ep0["cost"] == pytest.approx(2634.0, abs=0.05) and ep0["df"] == 78
