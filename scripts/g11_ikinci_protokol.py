"""Doğrulama maliyetine göre seçilen modelin değerlendirme maliyetini hesaplar.
Her tekrarda 30 modelden beşini rastgele seçer ve doğrulama maliyeti en düşük modeli değerlendirir.
Seçimi 2.000 kez yineler ve sonuçların ortadaki %95'ini özetler."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
import pandas as pd
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
C = ["scenario", "policy", "kind", "train_seed", "eval_seed", "cost"]
N_SEC, B, RNG = 5, 2000, 20261127


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dogrulama", default="data/campaign/g11v")
    ap.add_argument("--sinama", default="data/campaign/g11t")
    ap.add_argument("--out", default="data/reports/g11t/ikinci_protokol.json")
    a = ap.parse_args()
    v = pd.read_parquet(pathlib.Path(a.dogrulama) / "summary.parquet", columns=C)
    t = pd.read_parquet(pathlib.Path(a.sinama) / "summary.parquet", columns=C)
    v, t = v[v.kind == "rl"], t[t.kind == "rl"]
    rng = np.random.default_rng(RNG)
    sonuc: dict = {"uretici": "scripts/g11_ikinci_protokol.py", "n_secim": N_SEC, "bootstrap": B,
                   "tohum": RNG, "senaryolar": {}}
    for sc in sorted(v.scenario.unique()):
        r = {}
        for p in sorted(v[v.scenario == sc].policy.unique()):
            vm = v[(v.scenario == sc) & (v.policy == p)].groupby("train_seed").cost.mean()
            tm = t[(t.scenario == sc) & (t.policy == p)].groupby("train_seed").cost.mean().reindex(vm.index)
            ids = vm.index.values
            sec = np.empty(B)
            for b in range(B):
                d = rng.choice(ids, N_SEC, replace=False)
                sec[b] = tm[d[np.argmin(vm[d].values)]]
            lo, hi = np.percentile(sec, [2.5, 97.5])
            s30 = int(vm.idxmin())
            r[p] = {"secim5_ort": round(float(sec.mean()), 2), "secim5_alt": round(float(lo), 2),
                    "secim5_ust": round(float(hi), 2), "model30_ort": round(float(tm.mean()), 2),
                    "secim30_tohum": s30, "secim30_sinama": round(float(tm[s30]), 2),
                    "sinama_en_iyi": round(float(tm.min()), 2), "n_model": int(len(tm))}
            print(f"{sc:6} {p:12} 5 model arasından seçilenin ortalama sınama maliyeti {sec.mean():7.1f} [{lo:7.1f}, {hi:7.1f}]  30 modelin ortalama sınama maliyeti {tm.mean():7.1f}")
        sonuc["senaryolar"][sc] = r
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
