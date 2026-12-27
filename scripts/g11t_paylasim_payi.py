"""Paylaşım öncelikli kuralda paylaşımla ve ikameyle gelen birimleri sayar.
Her değerlendirme tohumu için maliyeti `g11t` kayıtlarıyla karşılaştırır."""

import json, pathlib, sys
import numpy as np, pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "experiments")]
import run_campaign as RC, paylasim_payi_senaryolar as PP
sp = RC.load_spec(str(R / "configs/campaign/g11t.yaml")); kok = R / "data/campaign/g11t"; out = {}
f1, m1 = RC._ref_policy("B1_kural")
def olc(ad, cfg, dizin):
    x1, x2 = (pd.read_parquet(dizin / f"{p}.parquet").sort_values("eval_seed") for p in ("B1_kural", "B2_greedy_substitute"))
    r = np.array([PP.kos(cfg, f1, int(s), m1) for s in x1.eval_seed])
    assert np.allclose(r[:, 0], x1.cost.values), (ad, r[:3, 0], x1.cost.values[:3])
    pay, ik = r[:, 1], r[:, 2]; f = x2.cost.values - x1.cost.values
    out[ad] = dict(n=len(r), paylasim_ort=float(pay.mean()), ikame_ort=float(ik.mean()), pay_yuzde=float(100*pay.sum()/(pay.sum()+ik.sum())),
        paylasimli=int((pay > 0).sum()), b1=float(x1.cost.mean()), b2=float(x2.cost.mean()), fark=float(f.mean()), fark_yuzde=float(100*f.mean()/x2.cost.mean()))
    print(ad, {k: round(v, 3) for k, v in out[ad].items()}, flush=True)
for sc in sp["scenarios"]:
    d = kok / "eval" / sc["key"]
    if (d / "B1_kural.parquet").exists() and sc["key"] in ("det","emp","partial","poisson","full","hard1","hard2","hard3","tta14","tta28","det_tta14","det_tta28"):
        olc(sc["key"], RC.scenario_config(sp, sc), d)
kaynak = next(s for s in sp["scenarios"] if s["key"] == sp["shift"]["source_scenario"])
for k in sp["shift"]["k_grid"]:
    for dur in sp["shift"]["dur_grid"]:
        olc(f"k{k}_d{dur}", RC.shifted_config(RC.scenario_config(sp, kaynak), k, dur), kok / "shift" / f"k{k}_d{dur}")
json.dump(out, open(R / "data/reports/g11t/paylasim_payi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
