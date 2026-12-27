"""Kesin çözüm yöntemlerinin ve öğrenen politikaların çalışma sürelerini karşılaştırır.
Çözüm ve karar sürelerini tek iş parçacığıyla ölçer. Eğitim sürelerini deney kayıtlarından alır."""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import run_campaign as RC  # noqa: E402

LEARN = ["IPPO_local", "IPPO_shared", "MAPPO_ctde", "B4_central", "IPPO_ctrl"]


def _t(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g9.yaml"))
    ap.add_argument("--scenario", default="emp")
    ap.add_argument("--hard", default="hard1")
    ap.add_argument("--ortak", action="store_true", help="Sınırlı ikame kapasitesinde ortak DP modellerini de çözer. Bu işlem uzun sürebilir.")
    ap.add_argument("--n-oracle", type=int, default=10)
    ap.add_argument("--n-episodes", type=int, default=10)
    ap.add_argument("--olay-sirasi", dest="olay_sirasi", choices=["ortam", "once"], default="ortam",
                    help="Serbest DP'de ortam seçilirse tedarik siparişten sonra (dp_serbest_o), once seçilirse tedarik siparişten önce (dp_serbest) gerçekleşir.")
    a = ap.parse_args()
    vs = a.olay_sirasi == "ortam"

    spec = RC.load_spec(a.spec)
    RC._set_threads(spec)
    sc = next(s for s in spec["scenarios"] if s["key"] == a.scenario)
    cfg = RC.scenario_config(spec, sc)
    seeds = list(sc["eval_seeds"])
    rep = {"deney": spec.get("name", "g9"), "makine": {"platform": platform.system(), "python": platform.python_version(),
                      "torch_threads": int(spec["torch_threads"])}, "senaryo": a.scenario,
           "serbest_dp_olay_sirasi": a.olay_sirasi, "satirlar": []}
    rows = rep["satirlar"]

    from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream
    from isn_ripple.baselines.dp_central import simulate_policy, solve_dp_central
    from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space

    res, ts = _t(solve_dp_rl_space, cfg)
    _, tu = _t(drive_env, res, cfg, seed=seeds[0])
    rows.append({"yontem": "Kısıtlı DP (firma başına)", "cozme_s": ts, "bolum_s": tu, "n_durum": int(res.n_states)})
    res, ts = _t(solve_dp_central, cfg, varis_siparisten_sonra=vs)
    _, tu = _t(simulate_policy, res, demand_stream(cfg, seeds[0]))
    rows.append({"yontem": "Serbest DP (firma başına)", "cozme_s": ts, "bolum_s": tu, "n_durum": int(res.n_states)})

    per = []
    for s in seeds[:a.n_oracle]:
        dem = demand_stream(cfg, s)
        _, t1 = _t(build_env_oracle, cfg, demand=dem, disrupt=True, budget=None)
        per.append(t1)
    rows.append({"yontem": "Planlayıcı (MILP), gerçekleşme başına", "cozme_s": float(np.median(per)),
                 "cozme_s_min": float(min(per)), "cozme_s_max": float(max(per)), "n_gerceklesme": len(per),
                 "not": f"{len(seeds)} gerçekleşme için toplam ≈ {np.median(per) * len(seeds):.0f} s"})

    if a.ortak:
        from isn_ripple.baselines.dp_joint import solve_dp_central_joint, solve_dp_rl_joint
        hsc = next(s for s in spec["scenarios"] if s["key"] == a.hard)
        hcfg = RC.scenario_config(spec, hsc)
        res, ts = _t(solve_dp_rl_joint, hcfg)
        rows.append({"yontem": f"Ortak kısıtlı DP ({a.hard})", "cozme_s": ts, "n_durum": int(res.n_states)})
        res, ts = _t(solve_dp_central_joint, hcfg, varis_siparisten_sonra=vs)
        rows.append({"yontem": f"Ortak serbest DP ({a.hard})", "cozme_s": ts, "n_durum": int(res.n_states)})

    out_root = spec["_out"]
    for p in LEARN:
        js = sorted((out_root / "train" / a.scenario).glob(f"{p}_s*.json"))
        walls = [json.loads(f.read_text(encoding="utf-8"))["wall_time_s"] for f in js]
        row = {"yontem": f"{p} (eğitim, kampanya kaydı)", "n_model": len(walls)}
        if walls:
            row.update({"egitim_s_medyan": float(np.median(walls)), "egitim_s_min": float(min(walls)),
                        "egitim_s_max": float(max(walls)),
                        "not": "On iki eğitim aynı anda çalışırken ölçüldü, tek başına daha kısa sürebilir"})
        try:
            kind, fn, info = RC._load_policy(spec, a.scenario, p, 0)
            ep = []
            for s in seeds[:a.n_episodes]:
                if kind == "gym":
                    _, t1 = _t(RC._episode_gym, cfg, fn, s)
                else:
                    _, t1 = _t(RC._episode_parallel, cfg, fn, s, info, True)
                ep.append(t1)
            row["bolum_s"] = float(np.median(ep))
        except FileNotFoundError as e:
            row["bolum_s_hata"] = str(e)
        rows.append(row)

    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    ad = f"sure_raporu_{spec.get('name', 'g9')}"
    (out / f"{ad}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ["yontem", "cozme_s", "bolum_s", "egitim_s_medyan", "egitim_s_min", "egitim_s_max", "n_durum", "not"]
    md = ["# Süre raporu (`experiments/sure_raporu.py`)", "",
          f"Makine: {rep['makine']['platform']}, torch iş parçacığı {rep['makine']['torch_threads']}. "
          f"Senaryo: {a.scenario}. Süreler saniye cinsindendir.", "",
          "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        md.append("| " + " | ".join(f"{r[k]:.3f}" if isinstance(r.get(k), float) else str(r.get(k, ""))
                                    for k in keys) + " |")
    (out / f"{ad}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
