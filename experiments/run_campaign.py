"""Deney tanımına göre modelleri eğitir, politikaları değerlendirir ve kesin çözümleri hesaplar.
Kaydedilen modelleri eğitimden ayrı tohumlarla değerlendirir. Eşik seçimi için de ayrı tohumlar kullanır."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import dataclasses
import datetime as dt
import json
import os
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

import numpy as np  # noqa: E402
import yaml  # noqa: E402

WAIT, SHARE, BOOST, SUBSTITUTE = 0, 1, 2, 3
K_GRID = (0.5, 1.0, 2.0)          # Kayıtlı stoklardan başka eşikler için de ilk geçiş zamanı hesaplanabilir.
EXACT_CHUNK = 25
JOINT_KINDS = ("dp_serbest", "dp_serbest_o", "dp_rl")
# `dp_serbest` tedariki müşteri siparişinden önce, `dp_serbest_o` ise sonra stoka ekler.
SERBEST_KINDS = {"dp_serbest": False, "dp_serbest_o": True}
KIND_RANK = {"ref": 0, "exact": 1, "train": 2, "eval": 3, "shift": 4}


def _seed_list(s, default_n: int) -> list[int]:
    if s is None:
        return list(range(default_n))
    if isinstance(s, list):
        return [int(x) for x in s]
    return list(range(int(s.get("start", 0)), int(s.get("start", 0)) + int(s["n"])))


def load_spec(path: str, args=None) -> dict:
    spec = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    spec["_path"] = str(path)
    spec["train_seeds"] = _seed_list(spec.get("train_seeds"), 10)
    spec["eval_seeds"] = _seed_list(spec.get("eval_seeds"), 100)
    spec.setdefault("timesteps", 600_000)
    spec.setdefault("rollout", 2048)
    spec.setdefault("torch_threads", 1)
    spec.setdefault("reference_policies", ["B0_noop", "B1_kural", "B2_greedy_substitute"])
    # Eşik seçimi için kullanılan tohumlar değerlendirme tohumlarından ayrı tutulur.
    spec["tuning_seeds"] = _seed_list(spec.get("tuning_seeds") or {"start": 500_000, "n": 100}, 100)
    spec["config_overrides"] = dict(spec.get("config_overrides") or {})
    for sc in spec["scenarios"]:
        sc.setdefault("phase", 1)
        sc.setdefault("exact", [])
        sc.setdefault("overrides", {})
        sc["eval_seeds"] = (_seed_list(sc["eval_seeds"], 0) if "eval_seeds" in sc
                            else list(spec["eval_seeds"]))
        sc["train_seeds"] = (list(spec["train_seeds"])[: int(sc["train_n"])] if sc.get("train_n")
                             else list(spec["train_seeds"]))
    if spec.get("shift"):
        sh = spec["shift"]
        sh.setdefault("phase", 6)
        sh["eval_seeds"] = _seed_list(sh.get("eval_seeds"), 100)
    if args is not None:
        if getattr(args, "smoke", False):
            spec["timesteps"] = 3000
            spec["train_seeds"] = spec["train_seeds"][:2]
            spec["eval_seeds"] = spec["eval_seeds"][:4]
            for sc in spec["scenarios"]:
                sc["eval_seeds"] = sc["eval_seeds"][:4]
                sc["train_seeds"] = sc["train_seeds"][:2]
            if spec.get("shift"):
                spec["shift"]["eval_seeds"] = spec["shift"]["eval_seeds"][:3]
            spec["tuning_seeds"] = spec["tuning_seeds"][:4]
            for p in spec["rl_policies"]:
                if "timesteps" in p:
                    p["timesteps"] = 3000
            spec["out_root"] = spec["out_root"].rstrip("/") + "_smoke"
        if getattr(args, "timesteps", None):
            spec["timesteps"] = int(args.timesteps)
        if getattr(args, "train_n", None):
            spec["train_seeds"] = spec["train_seeds"][: int(args.train_n)]
            for sc in spec["scenarios"]:
                sc["train_seeds"] = sc["train_seeds"][: int(args.train_n)]
        if getattr(args, "eval_n", None):
            spec["eval_seeds"] = spec["eval_seeds"][: int(args.eval_n)]
            for sc in spec["scenarios"]:
                sc["eval_seeds"] = sc["eval_seeds"][: int(args.eval_n)]
        if getattr(args, "out_root", None):
            spec["out_root"] = args.out_root
        if getattr(args, "phases", None):
            keep = {int(p) for p in args.phases}
            spec["scenarios"] = [sc for sc in spec["scenarios"] if int(sc["phase"]) in keep]
            if spec.get("shift") and int(spec["shift"]["phase"]) not in keep:
                spec["shift"] = None
        if getattr(args, "scenarios", None):
            keep = set(args.scenarios)
            spec["scenarios"] = [sc for sc in spec["scenarios"] if sc["key"] in keep]
            if spec.get("shift") and spec["shift"]["source_scenario"] not in keep:
                spec["shift"] = None
    from isn_ripple.rl.pettingzoo_env import EPISODE_SEED_LO
    tun = set(spec["tuning_seeds"])
    if max(tun) >= EPISODE_SEED_LO:
        raise ValueError("tuning_seeds içinde eğitim bölümlerine ayrılan aralıkta (>= 1e6) tohum var.")
    for sc in spec["scenarios"]:
        if tun & set(sc["eval_seeds"]):
            raise ValueError(f"{sc['key']}: tuning_seeds değerlendirme tohumlarıyla kesişiyor")
    spec["_out"] = (ROOT / spec["out_root"]) if not pathlib.Path(spec["out_root"]).is_absolute() \
        else pathlib.Path(spec["out_root"])
    return spec


def _set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def scenario_config(spec: dict, sc: dict) -> dict:
    """Temel ayarlara önce deneyin, ardından senaryonun ayarlarını uygular."""
    from isn_ripple.simulation.env import _normalize_keys
    p = pathlib.Path(sc["base_config"])
    if not p.is_absolute():
        p = ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg = _normalize_keys(cfg)
    cfg["stochasticity"] = sc["stochasticity"]
    if sc["stochasticity"] == "empirical":
        cfg.setdefault("stokastisite", {})["demand_quantity_dist"] = "empirical"
    for k, v in (spec.get("config_overrides") or {}).items():
        _set_dotted(cfg, k, v)
    for k, v in (sc.get("overrides") or {}).items():
        _set_dotted(cfg, k, v)
    return cfg


def shifted_config(base_cfg: dict, k: int, dur: int) -> dict:
    """Talep miktarı dağılımını koruyarak teslim süresinin gama dağılımını ve kesinti süresini değiştirir."""
    cfg = copy.deepcopy(base_cfg)
    cfg["stochasticity"] = "full"
    cfg.setdefault("stokastisite", {})["lt_gamma_shape_k"] = int(k)
    cfg.setdefault("disrupsiyon", {})["disrupt_recovery_duration"] = int(dur)
    return cfg


@dataclasses.dataclass(frozen=True)
class Job:
    kind: str
    phase: int
    scen: str
    policy: str
    seed: int            # Bu alan eğitim tohumunu, referanslar için −1 değerini veya kesin çözümün parça indisini tutar.
    out: str             # Dosya yolu çıktı klasörüne göre belirtilir.
    extra: tuple = ()

    @property
    def key(self) -> str:
        e = ""
        if self.extra and len(self.extra) == 2:
            e = f"_k{self.extra[0]}_d{self.extra[1]}"
        elif self.extra:
            e = f"_{self.extra[0]}"
        return f"{self.kind}:{self.scen}{e}:{self.policy}:{self.seed}"

    def sort_key(self):
        return (self.phase, KIND_RANK[self.kind], self.scen, self.policy, self.seed)


def _ckpt_ext(algo: str) -> str:
    return "zip" if algo in ("b4", "ippo") else "pt"


def build_jobs(spec: dict) -> tuple[list[Job], dict[str, str]]:
    """Deneydeki işleri ve aralarındaki bağımlılıkları belirler."""
    jobs: list[Job] = []
    deps: dict[str, str] = {}
    pol_by_name = {p["name"]: p for p in spec["rl_policies"]}
    def _pols(sc):   # Senaryoya özgü listeler deneyin genel politika listelerinin yerini alır.
        names = sc.get("policies")
        return [p for p in spec["rl_policies"] if names is None or p["name"] in names]

    def _refs(sc):
        return sc.get("reference_policies", spec["reference_policies"])

    for sc in spec["scenarios"]:
        s, ph = sc["key"], int(sc["phase"])
        for ref in _refs(sc):
            jobs.append(Job("ref", ph, s, ref, -1, f"eval/{s}/{ref}.parquet"))
        n_eval = len(sc["eval_seeds"])
        n_chunks = max(1, (n_eval + EXACT_CHUNK - 1) // EXACT_CHUNK)
        for kind in sc["exact"]:
            if sc.get("exact_joint") and kind in JOINT_KINDS:
                # Ortak DP bir kez çözülür. Son parçanın yazılması işin tamamlandığını gösterir.
                jobs.append(Job("exact", ph, s, kind, 0, f"exact/{s}/{kind}_c{n_chunks - 1:03d}.parquet",
                                ("joint",)))
                continue
            for c in range(0, n_chunks):
                jobs.append(Job("exact", ph, s, kind, c, f"exact/{s}/{kind}_c{c:03d}.parquet"))
        for p in _pols(sc):
            for seed in sc["train_seeds"]:
                tr = Job("train", ph, s, p["name"], seed,
                         f"train/{s}/{p['name']}_s{seed}.json")
                ev = Job("eval", ph, s, p["name"], seed, f"eval/{s}/{p['name']}_s{seed}.parquet")
                jobs += [tr, ev]
                deps[ev.key] = tr.key
    sh = spec.get("shift")
    if sh:
        src = sh["source_scenario"]
        if src in {sc["key"] for sc in spec["scenarios"]}:
            ph = int(sh["phase"])
            src_sc = next(sc for sc in spec["scenarios"] if sc["key"] == src)
            src_seeds = src_sc["train_seeds"]
            for k in sh["k_grid"]:
                for d in sh["dur_grid"]:
                    tag = f"k{k}_d{d}"
                    for ref in _refs(src_sc):
                        jobs.append(Job("shift", ph, src, ref, -1, f"shift/{tag}/{ref}.parquet", (k, d)))
                    for p in _pols(src_sc):
                        for seed in src_seeds:
                            j = Job("shift", ph, src, p["name"], seed,
                                    f"shift/{tag}/{p['name']}_s{seed}.parquet", (k, d))
                            jobs.append(j)
                            deps[j.key] = f"train:{src}:{p['name']}:{seed}"
    _ = pol_by_name
    jobs.sort(key=Job.sort_key)
    return jobs, deps


def job_done(spec: dict, job: Job) -> bool:
    return (spec["_out"] / job.out).exists()


def _atomic_write_parquet(rows: list[dict], path: pathlib.Path) -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_npz(path: pathlib.Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_write_json(obj: dict, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _seed_all(seed: int) -> None:
    import random as pyr
    pyr.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def _set_threads(spec: dict) -> None:
    import torch
    torch.set_num_threads(int(spec.get("torch_threads", 1)))


class _EpisodeReturnRecorder:
    """Öğrenme eğrisi için her bölümün ortak getirisini kaydeder."""

    def __init__(self, env):
        self._env = env
        self.returns: list[float] = []
        self._acc = 0.0

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *a, **kw):
        self._acc = 0.0
        return self._env.reset(*a, **kw)

    def step(self, actions):
        out = self._env.step(actions)
        rew = out[1]
        self._acc += float(next(iter(rew.values())))
        terms = out[2]
        if (not self._env.agents) or all(terms.values()):
            self.returns.append(self._acc)
        return out


def _dig_episode_seeds(venv) -> list[int]:
    """Eğitimde kullanılan ortamın bölüm tohumlarını sarmalayıcılar içinde arar."""
    seen, stack = set(), [venv]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if hasattr(o, "episode_seeds") and isinstance(getattr(o, "episode_seeds"), list) \
                and hasattr(o, "possible_agents"):
            return list(o.episode_seeds)
        for attr in ("venv", "vec_envs", "par_env", "env", "envs", "aec_env", "unwrapped"):
            v = getattr(o, attr, None)
            if v is None or v is o:
                continue
            if isinstance(v, (list, tuple)):
                stack.extend(v)
            else:
                stack.append(v)
    return []


def _stream(seed: int) -> int:
    """Eğitim tohumundan bölüm tohumlarının başlangıç değerini hesaplar."""
    return 7_000_003 + 10_007 * int(seed)


def run_train(spec: dict, job: Job) -> dict:
    from isn_ripple.rl.gym_env import IsnGymEnv
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    _set_threads(spec)
    sc = next(s for s in spec["scenarios"] if s["key"] == job.scen)
    cfg = scenario_config(spec, sc)
    p = next(q for q in spec["rl_policies"] if q["name"] == job.policy)
    algo, info, seed = p["algo"], p.get("info_sharing", "local"), int(job.seed)
    timesteps = int(p.get("timesteps", spec["timesteps"]))
    hp = dict(p.get("hp") or {})
    ag = hp.pop("ag", None)
    sb3_hp = dict(hp)
    if ag is not None:
        sb3_hp["policy_kwargs"] = {"net_arch": [int(ag), int(ag)]}
    out = spec["_out"]
    ckpt = out / "ckpt" / job.scen / f"{job.policy}_s{seed}.{_ckpt_ext(algo)}"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt.with_name(ckpt.name + ".tmp")
    t0 = time.perf_counter()
    _seed_all(seed)
    curve: list[float] = []
    episode_seeds: list[int] = []

    if algo == "b4":
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        env = IsnGymEnv(cfg, disrupt_active=True, seed=seed, episode_seed_stream=_stream(seed))
        menv = Monitor(env)
        model = PPO("MlpPolicy", menv, seed=seed, verbose=0, **sb3_hp)
        model.learn(total_timesteps=timesteps)
        curve = [float(x) for x in menv.get_episode_rewards()]
        episode_seeds = list(env.episode_seeds)
        model.save(str(tmp_ckpt))
        saved = tmp_ckpt if tmp_ckpt.exists() else tmp_ckpt.with_suffix(tmp_ckpt.suffix + ".zip")
        os.replace(saved, ckpt)
    elif algo == "ippo":
        import supersuit as ss
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import VecMonitor

        class _Curve(BaseCallback):
            """Bölüm getirilerini `VecMonitor` kayıtlarından toplar."""

            def __init__(self):
                super().__init__()
                self.rets: list[float] = []

            def _on_step(self) -> bool:
                for inf in self.locals.get("infos", []):
                    ep = inf.get("episode")
                    if ep is not None:
                        self.rets.append(float(ep["r"]))
                return True

        base = IsnParallelEnv(cfg, info_sharing=info, seed=seed, episode_seed_stream=_stream(seed))
        venv = ss.pettingzoo_env_to_vec_env_v1(base)
        venv = ss.concat_vec_envs_v1(venv, num_vec_envs=1, num_cpus=1, base_class="stable_baselines3")
        venv = VecMonitor(venv)
        model = PPO("MlpPolicy", venv, verbose=0, **sb3_hp)
        cb = _Curve()
        model.learn(total_timesteps=timesteps, callback=cb)
        # Ödül ortak olduğu için her bölümden tek bir ajanın kaydı alınır.
        n_ag = len(base.possible_agents)
        curve = cb.rets[::n_ag]
        episode_seeds = _dig_episode_seeds(venv) or list(base.episode_seeds)
        model.save(str(tmp_ckpt))
        saved = tmp_ckpt if tmp_ckpt.exists() else tmp_ckpt.with_suffix(tmp_ckpt.suffix + ".zip")
        os.replace(saved, ckpt)
    elif algo in ("mappo", "ippo_ctde"):
        import torch

        import train_ctde as m
        critic_mode = "central" if algo == "mappo" else "local"
        device = torch.device("cpu")
        base = IsnParallelEnv(cfg, info_sharing=info, seed=seed, episode_seed_stream=_stream(seed))
        env = _EpisodeReturnRecorder(base)
        agents = list(base.possible_agents)
        obs_dim = base.observation_space(agents[0]).shape[0]
        n_actions = base.action_space(agents[0]).n
        hid = int(ag or 64)
        actor = m.Actor(obs_dim, n_actions, hidden=hid).to(device)
        cdim = obs_dim * len(agents) if critic_mode == "central" else obs_dim
        critic = m.Critic(cdim, hidden=hid).to(device)
        rollout = int(p.get("rollout", spec["rollout"]))
        agent_steps = rollout * len(agents)
        n_updates = max(1, timesteps // agent_steps)
        # `sb3` kipinde aktör ve değer ağı aynı Adam algoritmasını kullanır.
        sb3_kip = spec.get("ctde_guncelleme", "ayri") == "sb3"
        if sb3_kip:
            m.sb3_init(actor, critic)
            opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()),
                                   lr=float(hp.get("learning_rate", 3e-4)), eps=1e-5)
        else:
            opt_a = torch.optim.Adam(actor.parameters(), lr=float(hp.get("lr_actor", 3e-4)))
            opt_c = torch.optim.Adam(critic.parameters(), lr=float(hp.get("lr_critic", 1e-3)))
        for _ in range(n_updates):
            batch = m.collect(env, actor, critic, critic_mode, agents, rollout,
                              gamma=float(hp.get("gamma", 0.99)), lam=float(hp.get("gae_lambda", 0.95)),
                              device=device)
            if sb3_kip:
                m.ppo_update_sb3(actor, critic, critic_mode, opt, batch, agents,
                                 epochs=int(hp.get("n_epochs", 10)), clip=float(hp.get("clip_range", 0.2)),
                                 ent_coef=float(hp.get("ent_coef", 0.0)), batch_size=int(hp.get("batch_size", 64)),
                                 device=device)
            else:
                m.ppo_update(actor, critic, critic_mode, opt_a, opt_c, batch, agents,
                             epochs=int(hp.get("n_epochs", 10)), clip=float(hp.get("clip_range", 0.2)),
                             ent_coef=float(hp.get("ent_coef", 0.01)), device=device)
        curve = list(env.returns)
        episode_seeds = list(base.episode_seeds)
        torch.save({"state_dict": actor.state_dict(),
                    "meta": {"obs_dim": obs_dim, "n_actions": n_actions, "hidden": hid,
                             "info_sharing": info, "algo": algo, "seed": seed}}, tmp_ckpt)
        os.replace(tmp_ckpt, ckpt)
    else:
        raise ValueError(f"Bilinmeyen algoritma {algo!r}")

    wall = time.perf_counter() - t0
    tr_dir = out / "train" / job.scen
    _atomic_write_npz(tr_dir / f"{job.policy}_s{seed}.npz",
                      curve=np.asarray(curve, dtype=np.float32),
                      episode_seeds=np.asarray(episode_seeds, dtype=np.int64))
    meta = {"scenario": job.scen, "policy": job.policy, "algo": algo, "info_sharing": info,
            "train_seed": seed, "timesteps": timesteps, "hp": {**hp, **({"ag": ag} if ag else {})}, "n_episodes": len(curve),
            "distinct_episode_seeds": len(set(episode_seeds)),
            "wall_time_s": round(wall, 1), "torch_threads": int(spec["torch_threads"]),
            "checkpoint": str(ckpt.relative_to(out)).replace("\\", "/"),
            "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    _atomic_write_json(meta, out / job.out)   # JSON dosyasının varlığı eğitimin tamamlandığını gösterir.
    return {"wall": wall}


def _load_policy(spec: dict, scen: str, policy: str, seed: int, deterministic: bool = True,
                 ckpt_root: pathlib.Path | None = None):
    """Kaydedilen modeli yükleyerek ortam türünü ve eylem seçen işlevi döndürür."""
    p = next(q for q in spec["rl_policies"] if q["name"] == policy)
    algo, info = p["algo"], p.get("info_sharing", "local")
    base = spec["_out"] if ckpt_root is None else pathlib.Path(ckpt_root)
    ckpt = base / "ckpt" / scen / f"{policy}_s{seed}.{_ckpt_ext(algo)}"
    det = bool(deterministic)
    if algo == "b4":
        from stable_baselines3 import PPO
        model = PPO.load(str(ckpt), device="cpu")

        def fn(obs):
            # Merkezi ajan ortak karar için tek sayı, firmalara ayrı kararlar için bir dizi döndürür.
            return np.asarray(model.predict(obs, deterministic=det)[0])
        return "gym", fn, info
    if algo == "ippo":
        from stable_baselines3 import PPO
        model = PPO.load(str(ckpt), device="cpu")

        def fn(obs, env):
            return {a: int(model.predict(obs[a], deterministic=det)[0]) for a in env.agents}
        return "parallel", fn, info
    import torch

    import train_ctde as m
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    meta = blob["meta"]
    actor = m.Actor(meta["obs_dim"], meta["n_actions"], hidden=meta.get("hidden", 64))
    actor.load_state_dict(blob["state_dict"])
    actor.eval()

    def fn(obs, env):
        agents = list(env.agents)
        o = np.stack([obs[a] for a in agents], axis=0)
        with torch.no_grad():
            logits = actor.forward(torch.as_tensor(o, dtype=torch.float32))
            act = (torch.argmax(logits, dim=-1) if det
                   else torch.distributions.Categorical(logits=logits).sample())
        return {a: int(act[i].item()) for i, a in enumerate(agents)}
    return "parallel", fn, info


ESIK_GRID = [0, 1, 2, 3, 4, 5, 6, 7, 8, "hep"]
ESIK_REFS = {"B5_esik_ikame": "ikame", "B6_esik_hiyerarsi": "hiyerarsi"}


def _esik_policy(aile: str, k):
    """Malzeme ve ürün stokları toplamına göre ikame veya paylaşım öncelikli kuralı uygular.
    `hep` seçeneği stok eşiğini kaldırır. Ortamın karar zamanı kısıtı geçerliliğini korur."""
    def acik(f) -> bool:
        return k == "hep" or (f.m1_inventory + f.p_inventory) <= int(k)

    def fn(obs, env):
        acts = {a: env.code_for("wait") for a in env.agents}
        if not env.can_act():
            return acts
        col = env.network.collaboration
        for i, f in enumerate(env.network.factories):
            if not acik(f):
                continue
            if aile == "ikame":
                acts[env.agents[i]] = env.code_for("substitute")
            else:
                poz = f.m1_inventory + f.pending_collab
                if poz <= f.s:
                    ihtiyac = f.S - poz
                    f.pending_collab += ihtiyac
                    env.env.process(col._fulfill(f.factory_id, ihtiyac))
        return acts
    return fn


def _tune_esik(cfg: dict, aile: str, seeds: list[int]) -> tuple[object, dict]:
    """Ayar tohumlarında ortalama maliyeti en düşük eşiği seçer ve eşitlikte ilk adayı alır."""
    tablo = {}
    for k in ESIK_GRID:
        cs = [_episode_parallel(cfg, _esik_policy(aile, k), s, "local", True)["cost"] for s in seeds]
        tablo[str(k)] = float(np.mean(cs))
    best = min(ESIK_GRID, key=lambda k: tablo[str(k)])
    return best, tablo


def _ref_policy(name: str):
    """Referans politikanın eylem işlevini ve iş birliği kipini döndürür."""
    from isn_ripple.eval.crn_runner import greedy_substitute_policy, noop_policy
    if name == "B0_noop":
        return noop_policy, True
    if name == "B2_greedy_substitute":
        return greedy_substitute_policy, True
    if name == "B1_kural":
        return (lambda obs, env: {a: WAIT for a in env.agents}), False
    raise KeyError(f"Bilinmeyen referans politikası {name!r}")


def _episode_parallel(cfg: dict, fn, seed: int, info: str, collab_manual: bool) -> dict:
    """Paralel ortamda bir bölümün ölçümlerini ve firmaların günlük durumlarını kaydeder."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, info_sharing=info, seed=seed, collab_manual=collab_manual)
    obs, _ = env.reset(seed=seed)
    agents = list(env.possible_agents)
    facs = env.network.factories
    m1 = [[f.m1_inventory for f in facs]]
    pp = [[f.p_inventory for f in facs]]
    acts, disr = [], []
    team_r, done, info_d = 0.0, False, {}
    while not done:
        a = fn(obs, env)
        acts.append([env.mech_code(a[ag]) for ag in agents])
        disr.append(int(bool(env.network.supplier.is_disrupted)))
        obs, rew, terms, _tr, info_d = env.step(a)
        team_r += float(next(iter(rew.values())))
        m1.append([f.m1_inventory for f in facs])
        pp.append([f.p_inventory for f in facs])
        done = (not env.agents) or all(terms.values())
    s = env.metrics.summary()
    return {"cost": -team_r, "df": float(s["demand_fulfillment"]),
            "fill": float(s.get("unit_fill_rate", float("nan"))),
            "lost_orders": float(s["lost_sales"]), "late": float(s["late_deliveries"]),
            "units_lost": float(s.get("units_lost", float("nan"))),
            "sub_units": float(env.network.collaboration.substitute_units),
            "m1": m1, "p": pp, "acts": acts, "disr": disr, "step_days": env.step_days,
            "horizon": float(env.horizon)}


def _episode_gym(cfg: dict, fn, seed: int) -> dict:
    """Merkezi ajanın bir bölümdeki kararlarını ve performansını kaydeder."""
    from isn_ripple.rl.gym_env import IsnGymEnv
    env = IsnGymEnv(cfg, disrupt_active=True, seed=seed)
    obs, _ = env.reset(seed=seed)
    facs = env.network.factories
    m1 = [[f.m1_inventory for f in facs]]
    pp = [[f.p_inventory for f in facs]]
    acts, disr = [], []
    total_r, done, info_d = 0.0, False, {}
    while not done:
        a = fn(obs)
        acts.append(env.mech_codes(a))
        disr.append(int(bool(env.network.supplier.is_disrupted)))
        obs, r, term, trunc, info_d = env.step(a)
        total_r += float(r)
        m1.append([f.m1_inventory for f in facs])
        pp.append([f.p_inventory for f in facs])
        done = bool(term or trunc)
    s = env.metrics.summary()
    return {"cost": -total_r, "df": float(s["demand_fulfillment"]),
            "fill": float(s.get("unit_fill_rate", float("nan"))),
            "lost_orders": float(s["lost_sales"]), "late": float(s["late_deliveries"]),
            "units_lost": float(s.get("units_lost", float("nan"))),
            "sub_units": float(env.network.collaboration.substitute_units),
            "m1": m1, "p": pp, "acts": acts, "disr": disr, "step_days": env.step_days,
            "horizon": float(env.horizon)}


def _tau_k(m1, p, step_days: int, horizon: float, k: float) -> tuple[float, int]:
    """Herhangi bir firmanın toplam stokunun eşik altına ilk düştüğü zamanı bulur.
    Stok eşik altına düşmezse gözlemi planlama ufkunun sonunda sansürler."""
    tot = np.asarray(m1, dtype=float) + np.asarray(p, dtype=float)
    below = (tot < k).any(axis=1)
    idx = np.argmax(below) if below.any() else -1
    if idx < 0:
        return float(horizon), 1
    return float(min(idx * step_days, horizon)), 0


def _eval_rows(ep: dict, base: dict) -> dict:
    row = dict(base)
    row.update({k: ep[k] for k in ("cost", "df", "fill", "lost_orders", "late", "units_lost", "sub_units")})
    for k in K_GRID:
        tau, cens = _tau_k(ep["m1"], ep["p"], ep["step_days"], ep["horizon"], k)
        row[f"tau_k{k:g}"] = tau
        row[f"cens_k{k:g}"] = cens
    acts = np.asarray(ep["acts"])
    disr = np.asarray(ep["disr"]).astype(bool)
    row["n_share"] = int((acts == SHARE).sum())
    row["n_boost"] = int((acts == BOOST).sum())
    row["n_sub"] = int((acts == SUBSTITUTE).sum())
    eff = (acts == SHARE) | (acts == SUBSTITUTE)
    row["p_eff"] = float(eff[disr].sum() / eff.sum()) if eff.sum() > 0 else float("nan")
    return row


def _run_eval_set(cfg: dict, fn_kind: str, fn, info: str, collab_manual: bool,
                  seeds: list[int], base_row: dict, out_parquet: pathlib.Path,
                  out_traj: pathlib.Path) -> None:
    rows, M1, P, A, D = [], [], [], [], []
    step_days = 0
    for s in seeds:
        ep = (_episode_gym(cfg, fn, s) if fn_kind == "gym"
              else _episode_parallel(cfg, fn, s, info, collab_manual))
        rows.append(_eval_rows(ep, {**base_row, "eval_seed": int(s)}))
        M1.append(ep["m1"]); P.append(ep["p"]); A.append(ep["acts"]); D.append(ep["disr"])
        step_days = int(ep["step_days"])
    _atomic_write_npz(out_traj, m1=np.asarray(M1, dtype=np.int16), p=np.asarray(P, dtype=np.int16),
                      acts=np.asarray(A, dtype=np.int8), disr=np.asarray(D, dtype=np.int8),
                      eval_seeds=np.asarray(seeds, dtype=np.int64),
                      step_days=np.int64(step_days))
    _atomic_write_parquet(rows, out_parquet)   # Parquet dosyası işin tamamlandığını gösterir.


def run_eval(spec: dict, job: Job) -> dict:
    _set_threads(spec)
    sc = next(s for s in spec["scenarios"] if s["key"] == job.scen)
    cfg = scenario_config(spec, sc)
    out = spec["_out"]
    t0 = time.perf_counter()
    base = {"scenario": job.scen, "policy": job.policy, "train_seed": int(job.seed),
            "kind": "rl" if job.kind == "eval" else "ref", "mode": sc["stochasticity"]}
    if job.kind == "ref" and job.policy in ESIK_REFS:
        aile = ESIK_REFS[job.policy]
        k, tablo = _tune_esik(cfg, aile, spec["tuning_seeds"])
        _atomic_write_json({"scenario": job.scen, "policy": job.policy, "aile": aile, "secilen_k": str(k),
                            "ayar_tohumlari": [int(spec["tuning_seeds"][0]), int(spec["tuning_seeds"][-1]),
                                               len(spec["tuning_seeds"])],
                            "ayar_ortalamalari": tablo},
                           out / "eval" / job.scen / f"{job.policy}_ayar.json")
        _run_eval_set(cfg, "parallel", _esik_policy(aile, k), "local", True, sc["eval_seeds"],
                      {**base, "esik_k": str(k)},
                      out / job.out, out / "traj" / job.scen / f"{job.policy}.npz")
    elif job.kind == "ref":
        fn, manual = _ref_policy(job.policy)
        _run_eval_set(cfg, "parallel", fn, "local", manual, sc["eval_seeds"], base,
                      out / job.out, out / "traj" / job.scen / f"{job.policy}.npz")
    else:
        kind, fn, info = _load_policy(spec, job.scen, job.policy, job.seed)
        _run_eval_set(cfg, kind, fn, info, True, sc["eval_seeds"], base,
                      out / job.out, out / "traj" / job.scen / f"{job.policy}_s{job.seed}.npz")
    return {"wall": time.perf_counter() - t0}


def run_shift(spec: dict, job: Job) -> dict:
    _set_threads(spec)
    sh = spec["shift"]
    sc = next(s for s in spec["scenarios"] if s["key"] == job.scen)
    k, d = job.extra
    cfg = shifted_config(scenario_config(spec, sc), k, d)
    out = spec["_out"]
    tag = f"k{k}_d{d}"
    t0 = time.perf_counter()
    base = {"scenario": f"shift_{tag}", "policy": job.policy, "train_seed": int(job.seed),
            "kind": "ref" if job.seed < 0 else "rl", "mode": "full", "shift_k": int(k), "shift_dur": int(d)}
    if job.seed < 0 and job.policy in ESIK_REFS:
        # Dağılım değiştiğinde kaynak senaryonun eşiği korunur. Kayıt yoksa eşik kaynak senaryoda yeniden seçilir.
        aile = ESIK_REFS[job.policy]
        ayar = out / "eval" / job.scen / f"{job.policy}_ayar.json"
        if ayar.exists():
            k = json.loads(ayar.read_text(encoding="utf-8"))["secilen_k"]
            k = k if k == "hep" else int(k)
        else:
            k, _ = _tune_esik(scenario_config(spec, sc), aile, spec["tuning_seeds"])
        _run_eval_set(cfg, "parallel", _esik_policy(aile, k), "local", True, sh["eval_seeds"],
                      {**base, "esik_k": str(k)}, out / job.out,
                      out / "shift" / tag / f"traj_{job.policy}.npz")
    elif job.seed < 0:
        fn, manual = _ref_policy(job.policy)
        _run_eval_set(cfg, "parallel", fn, "local", manual, sh["eval_seeds"], base,
                      out / job.out, out / "shift" / tag / f"traj_{job.policy}.npz")
    else:
        kind, fn, info = _load_policy(spec, job.scen, job.policy, job.seed)
        _run_eval_set(cfg, kind, fn, info, True, sh["eval_seeds"], base,
                      out / job.out, out / "shift" / tag / f"traj_{job.policy}_s{job.seed}.npz")
    return {"wall": time.perf_counter() - t0}


def run_exact(spec: dict, job: Job) -> dict:
    _set_threads(spec)
    from isn_ripple.baselines.dp_joint import substitute_budget
    sc = next(s for s in spec["scenarios"] if s["key"] == job.scen)
    cfg = scenario_config(spec, sc)
    budget = substitute_budget(cfg)
    joint = bool(job.extra and job.extra[0] == "joint")
    from isn_ripple.simulation.env import _normalize_keys as _nk
    from isn_ripple.topology.network import g9_options
    if g9_options(_nk(cfg))["uyum_suresi"] > 0 and job.policy in ("oracle", *SERBEST_KINDS):
        raise ValueError(f"{job.scen}: uyum süresi sıfırdan büyükken {job.policy} tanımlı değil. Planlayıcı ve "
                         f"serbest DP uyum süresini modellemiyor. Yalnızca dp_rl kullanılabilir.")
    if budget is not None and job.policy in JOINT_KINDS and not joint:
        raise ValueError(f"{job.scen}: sınırlı ikame kapasitesinde firma başına {job.policy} geçersiz. "
                         f"Senaryoya `exact_joint: true` ekleyin.")
    seeds = (list(sc["eval_seeds"]) if joint
             else sc["eval_seeds"][job.seed * EXACT_CHUNK:(job.seed + 1) * EXACT_CHUNK])
    out = spec["_out"]
    t0 = time.perf_counter()
    rows = []
    base = {"scenario": job.scen, "policy": job.policy, "train_seed": -1, "kind": "exact",
            "mode": sc["stochasticity"]}
    if job.policy == "oracle":
        from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream
        for s in seeds:
            dem = demand_stream(cfg, s)
            # Geleceği bilen planlayıcı da dönemlik ikame kapasitesine uyar.
            o_min = build_env_oracle(cfg, demand=dem, disrupt=True, budget=budget)
            o_ts = build_env_oracle(cfg, demand=dem, disrupt=True, force_full=True, budget=budget)
            rows.append({**base, "eval_seed": int(s), "cost": float(o_min["total_cost"]),
                         "df": float(o_min.get("df", float("nan"))), "status": o_min["status"],
                         "cost_tamservis": float(o_ts["total_cost"]), "status_tamservis": o_ts["status"]})
    elif job.policy in SERBEST_KINDS and joint:
        from isn_ripple.baselines.b3_oracle_env import demand_stream
        from isn_ripple.baselines.dp_joint import simulate_central_joint, solve_dp_central_joint
        res = solve_dp_central_joint(cfg, varis_siparisten_sonra=SERBEST_KINDS[job.policy],
                                     cap_inv=int(spec.get("dp_cap_inv", 10)),
                                     cap_order=int(spec.get("dp_cap_order", 4)))
        for s in seeds:
            sim = simulate_central_joint(res, demand_stream(cfg, s))
            rows.append({**base, "eval_seed": int(s), "cost": float(sim["total_cost"]),
                         "df": float(sim["df"]), "expected": float(res.total),
                         "expected_iter0": float(res.value_iter0), "n_states": int(res.n_states),
                         "budget": int(budget) if budget is not None else -1, "joint": True,
                         "sub_units": float(sim["substitute_units"])})
    elif job.policy in SERBEST_KINDS:
        from isn_ripple.baselines.b3_oracle_env import demand_stream
        from isn_ripple.baselines.dp_central import simulate_policy, solve_dp_central
        res = solve_dp_central(cfg, varis_siparisten_sonra=SERBEST_KINDS[job.policy],
                               cap_inv=int(spec.get("dp_cap_inv", 10)), cap_order=int(spec.get("dp_cap_order", 4)))
        for s in seeds:
            sim = simulate_policy(res, demand_stream(cfg, s))
            rows.append({**base, "eval_seed": int(s), "cost": float(sim["total_cost"]),
                         "df": float(sim["df"]), "expected": float(res.total),
                         "n_states": int(res.n_states)})
    elif job.policy == "dp_rl" and joint:
        from isn_ripple.baselines.dp_joint import drive_env_joint, solve_dp_rl_joint
        res = solve_dp_rl_joint(cfg)
        for s in seeds:
            e = drive_env_joint(res, cfg, seed=s)
            rows.append({**base, "eval_seed": int(s), "cost": float(e["total_cost"]),
                         "df": float(e["df"]), "sub_units": float(e["substitute_units"]),
                         "expected": float(res.total), "n_states": int(res.n_states),
                         "budget": int(budget) if budget is not None else -1, "joint": True,
                         "state_mismatches": int(len(e.get("state_mismatches", [])))})
    elif job.policy == "dp_rl":
        from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
        res = solve_dp_rl_space(cfg)
        for s in seeds:
            e = drive_env(res, cfg, seed=s)
            rows.append({**base, "eval_seed": int(s), "cost": float(e["total_cost"]),
                         "df": float(e["df"]), "sub_units": float(e["substitute_units"]),
                         "expected": float(res.total), "n_states": int(res.n_states),
                         "state_mismatches": int(len(e.get("state_mismatches", [])))})
    else:
        raise ValueError(f"Bilinmeyen kesin çözüm türü {job.policy!r}")
    if joint:
        n_chunks = max(1, (len(seeds) + EXACT_CHUNK - 1) // EXACT_CHUNK)
        for c in range(n_chunks):
            part = rows[c * EXACT_CHUNK:(c + 1) * EXACT_CHUNK]
            _atomic_write_parquet(part, out / "exact" / job.scen / f"{job.policy}_c{c:03d}.parquet")
    else:
        _atomic_write_parquet(rows, out / job.out)
    return {"wall": time.perf_counter() - t0}


RUNNERS = {"train": run_train, "eval": run_eval, "ref": run_eval, "exact": run_exact, "shift": run_shift}


def _worker(spec_path: str, spec_overrides: dict, job: Job) -> dict:
    """Deney tanımını yeniden okuyarak işçi sürecinde tek bir işi yürütür."""
    spec = load_spec(spec_path, argparse.Namespace(**spec_overrides))
    t0 = time.perf_counter()
    try:
        if job_done(spec, job):
            return {"key": job.key, "status": "skipped", "wall": 0.0}
        RUNNERS[job.kind](spec, job)
        return {"key": job.key, "status": "ok", "wall": time.perf_counter() - t0}
    except Exception:  # noqa: BLE001 (hata kaydedilir, kampanya sürer)
        return {"key": job.key, "status": "error", "wall": time.perf_counter() - t0,
                "error": traceback.format_exc()}


_OVERRIDE_KEYS = ("smoke", "timesteps", "train_n", "eval_n", "out_root", "phases", "scenarios")


def _overrides(args) -> dict:
    return {k: getattr(args, k, None) for k in _OVERRIDE_KEYS}


def _log(spec: dict, msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    spec["_out"].mkdir(parents=True, exist_ok=True)
    with (spec["_out"] / "campaign.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _write_progress(spec: dict, jobs: list[Job], running: list[str], t_start: float,
                    walls: dict[str, list[float]], errors: int) -> dict:
    done = [j for j in jobs if job_done(spec, j)]
    per_phase: dict[str, dict] = {}
    for j in jobs:
        d = per_phase.setdefault(str(j.phase), {"done": 0, "total": 0})
        d["total"] += 1
        d["done"] += int(job_done(spec, j))
    per_kind: dict[str, dict] = {}
    for j in jobs:
        d = per_kind.setdefault(j.kind, {"done": 0, "total": 0})
        d["total"] += 1
        d["done"] += int(job_done(spec, j))
    prog = {"name": spec["name"], "done": len(done), "total": len(jobs),
            "pct": round(100 * len(done) / max(1, len(jobs)), 1),
            "running": running, "errors": errors,
            "elapsed_min": round((time.perf_counter() - t_start) / 60, 1),
            "mean_wall_s": {k: round(float(np.mean(v)), 1) for k, v in walls.items() if v},
            "per_phase": per_phase, "per_kind": per_kind,
            "updated": dt.datetime.now().isoformat(timespec="seconds")}
    _atomic_write_json(prog, spec["_out"] / "progress.json")
    return prog


def cmd_plan(spec: dict) -> None:
    jobs, deps = build_jobs(spec)
    print("=" * 78)
    print(f"Kampanya: {spec['name']}, çıktı: {spec['_out']}")
    print(f"eğitim tohumu n={len(spec['train_seeds'])}, değerlendirme tohumu n={len(spec['eval_seeds'])}, "
          f"timesteps={spec['timesteps']}, torch_threads={spec['torch_threads']}")
    print("=" * 78)
    by_phase: dict[int, dict[str, int]] = {}
    for j in jobs:
        by_phase.setdefault(j.phase, {}).setdefault(j.kind, 0)
        by_phase[j.phase][j.kind] += 1
    for ph in sorted(by_phase):
        scens = sorted({j.scen + (f"(k{j.extra[0]},d{j.extra[1]})" if len(j.extra) == 2 else "") for j in jobs if j.phase == ph})
        print(f"Aşama {ph}: {by_phase[ph]}, senaryolar: {', '.join(scens[:8])}{' …' if len(scens) > 8 else ''}")
    n_done = sum(job_done(spec, j) for j in jobs)
    n_train = sum(1 for j in jobs if j.kind == "train")
    print(f"Toplam iş: {len(jobs)} (bitmiş: {n_done}), eğitim sayısı: {n_train}")
    per = 9.0 * spec["timesteps"] / 600_000  # Tahminler tek iş parçacığında ölçülen sürelere dayanır ve dakika cinsindendir.
    for w in (1, 6, 12):
        print(f"  Yalnızca eğitim için tahmini süre ({w:>2} çalışan süreç): {n_train * per / 60 / w:.1f} saat "
              f"(eğitim başına yaklaşık {per:.0f} dk, değerlendirme ve kesin çözüm süreleri hariç)")


def cmd_status(spec: dict) -> None:
    jobs, _ = build_jobs(spec)
    p = spec["_out"] / "progress.json"
    if p.exists():
        prog = json.loads(p.read_text(encoding="utf-8"))
        print(json.dumps({k: prog[k] for k in ("done", "total", "pct", "elapsed_min", "errors",
                                               "mean_wall_s", "per_phase", "per_kind", "updated")},
                         indent=2, ensure_ascii=False))
    else:
        print("progress.json bulunamadı. Kampanya henüz çalıştırılmamış olabilir.")
    n_done = sum(job_done(spec, j) for j in jobs)
    print(f"Diske kaydedilen tamamlanmış işler: {n_done}/{len(jobs)}")


def _is_heavy(job: Job) -> bool:
    """İşin ortak DP çözümü gerektirip gerektirmediğini belirler."""
    return job.kind == "exact" and bool(job.extra) and job.extra[0] == "joint"


def _pick_next(queue: list[Job], ready, running_jobs, heavy_cap) -> Job | None:
    """Ortak DP işleri için eş zamanlı çalışma sınırını aşmayan ilk hazır işi seçer."""
    n_heavy = sum(1 for j in running_jobs if _is_heavy(j))
    for j in queue:
        if not ready(j):
            continue
        if heavy_cap is not None and _is_heavy(j) and n_heavy >= int(heavy_cap):
            continue
        return j
    return None


def cmd_run(spec: dict, args) -> int:
    jobs, deps = build_jobs(spec)
    spec["_out"].mkdir(parents=True, exist_ok=True)
    (spec["_out"] / "spec_resolved.json").write_text(
        json.dumps({k: v for k, v in spec.items() if not k.startswith("_")}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")
    pending = [j for j in jobs if not job_done(spec, j)]
    if getattr(args, "policies", None):
        pending = [j for j in pending if j.policy in set(args.policies)]
    _log(spec, f"Kampanya başladı. {len(jobs)} iş, {sum(job_done(spec, j) for j in jobs)} bitmiş, "
               f"{len(pending)} bekliyor, işçi={args.workers}, timesteps={spec['timesteps']}")
    if not pending:
        _log(spec, "yapılacak iş yok.")
        return 0
    done_keys = {j.key for j in jobs if job_done(spec, j)}
    running: dict[cf.Future, Job] = {}
    walls: dict[str, list[float]] = {}
    errors = 0
    t_start = time.perf_counter()
    ov = _overrides(args)
    max_w = int(args.workers)

    def ready(j: Job) -> bool:
        d = deps.get(j.key)
        return d is None or d in done_keys

    queue = list(pending)
    with cf.ProcessPoolExecutor(max_workers=max_w) as ex:
        try:
            while queue or running:
                while len(running) < max_w:
                    nxt = _pick_next(queue, ready, running.values(), spec.get("joint_max_parallel"))
                    if nxt is None:
                        break
                    queue.remove(nxt)
                    running[ex.submit(_worker, spec["_path"], ov, nxt)] = nxt
                if not running:
                    if queue:  # Ön koşulu başarısız olan işler hazır duruma gelemez.
                        _log(spec, f"Uyarı: {len(queue)} iş, ön koşulları sağlanmadığı için bekliyor. "
                                   f"Örneğin {queue[0].key} için gereken işler: {deps.get(queue[0].key)}")
                    break
                fut = next(cf.as_completed(list(running)))
                job = running.pop(fut)
                res = fut.result()
                if res["status"] == "ok":
                    done_keys.add(job.key)
                    walls.setdefault(job.kind, []).append(res["wall"])
                    _log(spec, f"Tamamlandı: {job.key}  ({res['wall'] / 60:.1f} dk)")
                elif res["status"] == "skipped":
                    done_keys.add(job.key)
                else:
                    errors += 1
                    _log(spec, f"Hata: {job.key}\n{res.get('error', '')}")
                prog = _write_progress(spec, jobs, [r.key for r in running.values()],
                                       t_start, walls, errors)
                if prog["done"] % 10 == 0 or not queue:
                    _log(spec, f"ilerleme {prog['done']}/{prog['total']} ({prog['pct']}%), "
                               f"{prog['elapsed_min']} dk, hata {errors}")
        except KeyboardInterrupt:
            _log(spec, "Ctrl+C ile bekleyen işler iptal edildi ve çalışan işler durduruldu. Kampanyayı yeniden başlatabilirsiniz.")
            for f in running:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            return 130
    _write_progress(spec, jobs, [], t_start, walls, errors)
    _log(spec, f"Kampanya bitti. Hata sayısı: {errors}, {(time.perf_counter() - t_start) / 60:.1f} dk")
    return 1 if errors else 0


def cmd_collect(spec: dict, ekle=None) -> int:
    """Değerlendirme ve kesin çözüm sonuçlarını tek tabloda birleştirir."""
    import pandas as pd
    out = spec["_out"]
    if ekle:
        old = pd.read_parquet(out / "summary.parquet")
        var = sorted(set(ekle) & set(old.policy.unique()))
        if var:
            print(f"Özette zaten var: {var}. Ekleme yapılmadı.")
            return 1
        files = sorted(f for k in ekle for f in (out / "exact").glob(f"*/{k}_c*.parquet"))
        if not files:
            print(f"Eklenecek dosya yok: {ekle}")
            return 1
        new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df = pd.concat([old, new], ignore_index=True)
        print(f"Özete eklenen satır sayısı: {len(new)} ({len(files)} dosya), önceki satır sayısı {len(old)}, yeni toplam {len(df)}")
    else:
        files = sorted(list((out / "eval").rglob("*.parquet")) + list((out / "exact").rglob("*.parquet"))
                       + list((out / "shift").rglob("*.parquet")))
        if not files:
            print("Birleştirilecek dosya yok.")
            return 1
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(out / "summary.parquet", index=False)
    if "fill" not in df:
        df["fill"] = float("nan")
    g = (df.groupby(["scenario", "kind", "policy"])
           .agg(n_rows=("cost", "size"), n_train=("train_seed", "nunique"),
                cost_mean=("cost", "mean"), cost_sd=("cost", "std"),
                df_mean=("df", "mean"), fill_mean=("fill", "mean"))
           .reset_index())
    kaynak = f"dosya: {len(files)}" if not ekle else f"önceki özet + {len(files)} dosya ({', '.join(ekle)})"
    lines = [f"# {spec['name']} kampanya özeti (`run_campaign.py collect`)", "",
             f"Üretim: {dt.datetime.now().isoformat(timespec='seconds')}, satır: {len(df)}, {kaynak}",
             "", "Ortalama maliyet ve standart sapma, tüm değerlendirme ve eğitim tohumlarının sonuçlarından birlikte hesaplanır.",
             "Eşli karşılaştırmalar ve istatistiksel analizler için `summary.parquet` dosyasını kullanın.", "",
             "| Senaryo | Tür | Politika | Satır sayısı | Eğitim sayısı | Ortalama maliyet | Standart sapma | Zamanında karşılanan sipariş (DF) | Karşılama oranı |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in g.iterrows():
        fm = "" if pd.isna(r.get("fill_mean", float("nan"))) else f"{r['fill_mean']:.3f}"
        lines.append(f"| {r['scenario']} | {r['kind']} | {r['policy']} | {int(r['n_rows'])} | {int(r['n_train'])} | "
                     f"{r['cost_mean']:.1f} | {0.0 if pd.isna(r['cost_sd']) else r['cost_sd']:.1f} | "
                     f"{r['df_mean']:.1f} | {fm} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nDosyalar: {out / 'summary.parquet'}, {out / 'summary.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Deney kampanyasını planlar, çalıştırır ve sonuçları özetler.")
    ap.add_argument("cmd", choices=["plan", "run", "status", "collect"])
    ap.add_argument("spec", help="deney tanımı, örneğin configs/campaign/g11t.yaml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--smoke", action="store_true", help="Kısa bir deneme yapar ve sonuçları ayrı bir dizine (_smoke) yazar.")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--train-n", dest="train_n", type=int, default=None)
    ap.add_argument("--eval-n", dest="eval_n", type=int, default=None)
    ap.add_argument("--out-root", dest="out_root", default=None)
    ap.add_argument("--phases", nargs="+", default=None, help="yalnızca belirtilen aşamalar (örn. 1 2)")
    ap.add_argument("--scenarios", nargs="+", default=None, help="yalnızca belirtilen senaryo anahtarları")
    ap.add_argument("--ekle", nargs="+", default=None,
                    help="collect işleminde mevcut özete yalnızca belirtilen kesin çözüm türlerinin satırlarını ekler")
    ap.add_argument("--policies", nargs="+", default=None,
                    help="run işleminde yalnızca belirtilen politikaları ve kesin çözüm türlerini çalıştırır (örn. dp_serbest_o)")
    args = ap.parse_args()
    spec = load_spec(args.spec, args)
    if args.cmd == "plan":
        cmd_plan(spec)
        return 0
    if args.cmd == "status":
        cmd_status(spec)
        return 0
    if args.cmd == "collect":
        return cmd_collect(spec, ekle=args.ekle)
    return cmd_run(spec, args)


if __name__ == "__main__":
    raise SystemExit(main())
