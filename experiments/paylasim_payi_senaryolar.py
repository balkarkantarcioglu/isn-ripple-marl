"""Paylaşım öncelikli kuralın stok paylaşımıyla karşıladığı miktarı ölçer.
Her senaryoda koşulsuz ikameyle maliyet farkını aynı talep gerçekleşmeleri üzerinden hesaplar."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

def kos(cfg, fn, seed, manual):
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, info_sharing="local", seed=seed, collab_manual=manual)
    obs, _ = env.reset(seed=seed)
    paylasim = [0.0]
    env.network.collaboration.on_transfer = lambda ev: paylasim.__setitem__(0, paylasim[0] + float(ev.get("share_qty", 0.0)))
    cost, done = 0.0, False
    while not done:
        obs, rew, terms, _tr, _i = env.step(fn(obs, env))
        cost += -float(next(iter(rew.values())))
        done = (not env.agents) or all(terms.values())
    c = env.network.collaboration
    return cost, paylasim[0], float(c.substitute_units), float(env.metrics.summary()["demand_fulfillment"])

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--senaryolar", default="det,tta14,tta28,det_tta14,det_tta28,emp,partial,poisson,full,hard1,hard2,hard3")
    a = ap.parse_args()
    import run_campaign as RC
    spec = RC.load_spec(str(ROOT / "configs/campaign/g10.yaml"))
    out = {"kaynak": "configs/campaign/g10.yaml", "senaryolar": {}}
    for key in a.senaryolar.split(","):
        sc = next(s for s in spec["scenarios"] if s["key"] == key)
        cfg = RC.scenario_config(spec, sc)
        ss = spec["eval_seeds"][: a.n] if sc["stochasticity"] != "deterministic" else spec["eval_seeds"][:1]
        f1, m1 = RC._ref_policy("B1_kural"); f2, m2 = RC._ref_policy("B2_greedy_substitute")
        b1 = np.array([kos(cfg, f1, int(s), m1) for s in ss]); b2 = np.array([kos(cfg, f2, int(s), m2) for s in ss])
        pay = b1[:, 1]; top = b1[:, 1] + b1[:, 2]
        fark = b1[:, 0] - b2[:, 0]
        out["senaryolar"][key] = {
            "tohum": len(ss), "paylasimli_tohum": int((pay > 0).sum()),
            "paylasim_birim_ort": float(pay.mean()), "ikame_birim_ort": float(b1[:, 2].mean()),
            "paylasim_payi_yuzde": float(100 * pay.sum() / max(top.sum(), 1e-12)),
            "b1_maliyet": float(b1[:, 0].mean()), "b2_maliyet": float(b2[:, 0].mean()),
            "b1_eksi_b2_ort": float(fark.mean()), "farkli_tohum": int(np.count_nonzero(np.abs(fark) > 1e-9)),
            "b1_df": float(b1[:, 3].mean()), "b2_df": float(b2[:, 3].mean())}
        print(key, out["senaryolar"][key], flush=True)
    rep = ROOT / "data/reports"; rep.mkdir(parents=True, exist_ok=True)
    (rep / "paylasim_payi_senaryolar.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Paylaşım öncelikli kuralda paylaşımın payı (g10)", "",
         "| Senaryo | Tohum sayısı | Paylaşım görülen tohum sayısı | Ortalama paylaşılan birim | Ortalama ikame birimi | Paylaşım payı (%) | Paylaşım öncelikli kuralın maliyeti | Koşulsuz ikamenin maliyeti | İlk maliyet − ikinci maliyet | Maliyetlerin farklı olduğu tohum sayısı |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in out["senaryolar"].items():
        L.append(f"| {k} | {v['tohum']} | {v['paylasimli_tohum']} | {v['paylasim_birim_ort']:.3f} | {v['ikame_birim_ort']:.2f} | {v['paylasim_payi_yuzde']:.2f} | {v['b1_maliyet']:.2f} | {v['b2_maliyet']:.2f} | {v['b1_eksi_b2_ort']:.3f} | {v['farkli_tohum']} |")
    (rep / "paylasim_payi_senaryolar.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
