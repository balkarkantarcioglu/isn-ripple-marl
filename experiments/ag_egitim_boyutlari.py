"""`g9` deneyindeki sinir ağlarının boyutlarını ve eğitim adımı sayılarını hesaplar."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass

HIDDEN = 64
EPISODE_DAYS = 120


def _npar(mod) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


def _mlp_params(i: int, o: int, h: int = HIDDEN) -> int:
    """İki gizli katmanlı tam bağlı ağdaki ağırlık ve sapma parametrelerini sayar."""
    return i * h + h + h * h + h + h * o + o


def boyutlar(spec: dict, key: str) -> dict:
    from stable_baselines3 import PPO

    import run_campaign as RC
    import train_ctde as m
    from isn_ripple.rl.gym_env import IsnGymEnv
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv

    sc = next(s for s in spec["scenarios"] if s["key"] == key)
    cfg = RC.scenario_config(spec, sc)
    g = IsnGymEnv(cfg, disrupt_active=True, seed=0)
    pol = PPO("MlpPolicy", g, seed=0, verbose=0).policy
    out = {"merkezi": {
        "girdi": int(g.observation_space.shape[0]),
        "eylem": [int(x) for x in g.action_space.nvec],
        "politika": _npar(pol.mlp_extractor.policy_net) + _npar(pol.action_net),
        "deger": _npar(pol.mlp_extractor.value_net) + _npar(pol.value_net),
    }}
    for info in ("local", "shared"):
        b = IsnParallelEnv(cfg, info_sharing=info, seed=0)
        ag = list(b.possible_agents)
        od, na = int(b.observation_space(ag[0]).shape[0]), int(b.action_space(ag[0]).n)
        out[f"ippo_{info}"] = {"girdi": od, "eylem": na, "ajan": len(ag),
                               "politika": _mlp_params(od, na), "deger": _mlp_params(od, 1)}
        if info == "local":
            a, c = m.Actor(od, na, hidden=HIDDEN), m.Critic(od * len(ag), hidden=HIDDEN)
            out["mappo"] = {"girdi": od, "kritik_girdi": od * len(ag), "eylem": na,
                            "politika": _npar(a), "deger": _npar(c)}
    return out


def butce(spec: dict, n_agents: int) -> dict:
    """Eğitim adımı sayısından her yöntem için güncelleme ve tam bölüm sayılarını hesaplar."""
    T, R, B, E = int(spec["timesteps"]), int(spec["rollout"]), 64, 10
    b4_upd = math.ceil(T / R)
    ippo_rollout = R * n_agents
    ippo_upd = math.ceil(T / ippo_rollout)
    mappo_upd = max(1, T // (R * n_agents))
    return {
        "merkezi": {"guncelleme": b4_upd, "ortam_gunu": b4_upd * R,
                    "bolum_tam": (b4_upd * R) // EPISODE_DAYS,
                    "gradyan": b4_upd * E * (R // B)},
        "ippo": {"guncelleme": ippo_upd, "ortam_gunu": ippo_upd * R,
                 "bolum_tam": (ippo_upd * R) // EPISODE_DAYS,
                 "gradyan": ippo_upd * E * (ippo_rollout // B)},
        # MAPPO her turda ortamı sıfırladığı için kalan günler sonraki bölüme aktarılmaz.
        "mappo": {"guncelleme": mappo_upd, "ortam_gunu": mappo_upd * R,
                  "bolum_tam": mappo_upd * (R // EPISODE_DAYS),
                  "gradyan": mappo_upd * E},
        "tur": {"tam_bolum": R // EPISODE_DAYS, "artik_gun": R % EPISODE_DAYS},
    }


def kayitlar(root: pathlib.Path) -> dict:
    import numpy as np
    eg, sure = collections.defaultdict(set), collections.defaultdict(list)
    for f in glob.glob(str(root / "train" / "*" / "*.npz")):
        pol = pathlib.Path(f).stem.rsplit("_s", 1)[0]
        eg[pol].add(int(len(np.load(f)["curve"])))
    for f in glob.glob(str(root / "train" / "*" / "*.json")):
        j = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
        sure[j["algo"]].append(float(j["wall_time_s"]) / 60.0)
    return {"egri_uzunlugu": {k: sorted(v) for k, v in eg.items()},
            "medyan_sure_dk": {k: round(statistics.median(v), 2) for k, v in sure.items()},
            "is_sayisi": {k: len(v) for k, v in sure.items()}}


def tavan(spec: dict) -> dict:
    import run_campaign as RC
    from isn_ripple.baselines.dp_central import solve_dp_central
    from isn_ripple.baselines.dp_joint import solve_dp_central_joint
    det = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == "det"))
    out = {"det_firma_basina": {
        f"{ci},{co}": round(solve_dp_central(det, cap_inv=ci, cap_order=co,
                                            varis_siparisten_sonra=True).total, 4)
        for ci, co in ((10, 4), (8, 3), (14, 6))}}
    sc = dict(next(s for s in spec["scenarios"] if s["key"] == "hard1"))
    sc["stochasticity"] = "deterministic"
    h1 = RC.scenario_config(spec, sc)
    out["hard1_det_ortak"] = {
        f"{ci},{co}": round(solve_dp_central_joint(h1, cap_inv=ci, cap_order=co,
                                                  varis_siparisten_sonra=True).total, 4)
        for ci, co in ((10, 4), (30, 10))}
    return out


def tavan_stokastik(spec: dict) -> dict:
    """Stok ve sipariş üst sınırlarının stokastik senaryolarda serbest DP maliyetine etkisini ölçer."""
    import run_campaign as RC
    from isn_ripple.baselines.dp_central import solve_dp_central
    from isn_ripple.baselines.dp_joint import solve_dp_central_joint
    g = lambda k: RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == k))
    out = {}
    for k in ("emp", "poisson", "partial"):
        cfg = g(k)
        out[f"{k}_firma_basina"] = {f"{ci},{co}": round(solve_dp_central(cfg, cap_inv=ci, cap_order=co,
                                                                      varis_siparisten_sonra=True).total, 4)
                                    for ci, co in ((8, 3), (10, 4), (14, 6), (16, 8))}
    for k in ("hard1", "hard2", "hard3"):
        cfg = g(k)
        out[f"{k}_ortak"] = {f"{ci},{co}": round(solve_dp_central_joint(cfg, cap_inv=ci, cap_order=co,
                                                                      varis_siparisten_sonra=True).total, 4)
                             for ci, co in ((8, 3), (10, 4), (10, 6), (14, 6), (16, 8))}
    return out


def main() -> int:
    import run_campaign as RC
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g9.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    ap.add_argument("--tavan", action="store_true")
    a = ap.parse_args()
    spec = RC.load_spec(a.spec)
    res = {"spec": pathlib.Path(a.spec).name,
           "boyut": {k: boyutlar(spec, k) for k in ("emp", "hard1")}}
    n_ag = res["boyut"]["emp"]["ippo_local"]["ajan"]
    res["butce"] = butce(spec, n_ag)
    camp = ROOT / spec["out_root"]
    if (camp / "train").exists():
        res["kayit"] = kayitlar(camp)
        eg = res["kayit"]["egri_uzunlugu"]
        bek = {"B4_central": res["butce"]["merkezi"]["bolum_tam"],
               "IPPO_local": res["butce"]["ippo"]["bolum_tam"],
               "IPPO_shared": res["butce"]["ippo"]["bolum_tam"],
               "MAPPO_ctde": res["butce"]["mappo"]["bolum_tam"]}
        for pol, n in bek.items():
            if pol in eg and eg[pol] != [n]:
                raise SystemExit(f"{pol} için kayıtlı eğrinin uzunluğu {eg[pol]}, hesaplanan uzunluk ise {n}.")
    if a.tavan:
        res["tavan"] = tavan(spec)
        res["tavan_stokastik"] = tavan_stokastik(spec)
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "ag_egitim_boyutlari.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    e, bu = res["boyut"]["emp"], res["butce"]
    L = ["# Ağ boyutları ve eğitim adımları", "",
         "| Ölçüt | Merkezi ajan | IPPO (yerel / paylaşımlı) | MAPPO |", "|---|---|---|---|",
         f"| Politika girdisi | {e['merkezi']['girdi']} | {e['ippo_local']['girdi']} / "
         f"{e['ippo_shared']['girdi']} | {e['mappo']['girdi']} |",
         f"| Değer girdisi | {e['merkezi']['girdi']} | {e['ippo_local']['girdi']} / "
         f"{e['ippo_shared']['girdi']} | {e['mappo']['kritik_girdi']} |",
         f"| Politika parametresi | {e['merkezi']['politika']} | {e['ippo_local']['politika']} / "
         f"{e['ippo_shared']['politika']} | {e['mappo']['politika']} |",
         f"| Değer parametresi | {e['merkezi']['deger']} | {e['ippo_local']['deger']} / "
         f"{e['ippo_shared']['deger']} | {e['mappo']['deger']} |",
         f"| Güncelleme | {bu['merkezi']['guncelleme']} | {bu['ippo']['guncelleme']} | "
         f"{bu['mappo']['guncelleme']} |",
         f"| Tam bölüm sayısı | {bu['merkezi']['bolum_tam']} | {bu['ippo']['bolum_tam']} | "
         f"{bu['mappo']['bolum_tam']} |",
         f"| Gradyan adımı | {bu['merkezi']['gradyan']} | {bu['ippo']['gradyan']} | "
         f"{bu['mappo']['gradyan']} |", "",
         f"İkame kapasitesi sınırlıyken (hard1) girdi boyutu merkezi ajan için {res['boyut']['hard1']['merkezi']['girdi']}, "
         f"yerel gözlem için {res['boyut']['hard1']['ippo_local']['girdi']}, paylaşımlı gözlem için "
         f"{res['boyut']['hard1']['ippo_shared']['girdi']} olur (kalan kapasite için +1 girdi).",
         f"Tur: {bu['tur']['tam_bolum']} tam bölüm + {bu['tur']['artik_gun']} gün."]
    if "kayit" in res:
        L += ["", f"Kayıtlı eğri uzunlukları: {res['kayit']['egri_uzunlugu']}",
              f"Medyan eğitim süresi (dk): {res['kayit']['medyan_sure_dk']} "
              f"(iş sayısı {res['kayit']['is_sayisi']})"]
    if "tavan" in res:
        L += ["", f"Tavanın serbest DP'nin beklenen toplam maliyetine etkisi: {res['tavan']}"]
    (o / "ag_egitim_boyutlari.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
