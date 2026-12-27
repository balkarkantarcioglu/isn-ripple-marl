"""Her senaryoda öğrenen yöntemlerin ortalama maliyetini yerel IPPO ile karşılaştırır.
%95 güven aralığını hesaplamak için iki yöntemin modellerini ayrı ayrı 2.000 kez yeniden örnekler."""

from __future__ import annotations
import argparse, json, pathlib
import numpy as np
import pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

SEN = ["emp", "hard1", "hard2", "hard3", "poisson", "full", "partial", "lam0", "lam2", "lam4", "lam6", "lam12",
       "p2", "p10", "p20", "det", "tta14", "tta28", "det_tta14", "det_tta28"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--out", default="data/reports/g11t/bilgi_yapisi_farklari.json")
    a = ap.parse_args()
    d = pd.read_parquet(pathlib.Path(a.kampanya) / "summary.parquet", columns=["scenario", "policy", "kind", "train_seed", "cost"])
    m = d[d.kind == "rl"].groupby(["scenario", "policy", "train_seed"]).cost.mean()
    rng = np.random.default_rng(1)
    out = {"uretici": "scripts/g11_bilgi_yapisi.py", "taban": "IPPO_local", "senaryolar": {}}
    for sc in SEN:
        base = m.loc[(sc, "IPPO_local")].values
        r = {}
        for p in ["IPPO_shared", "IPPO_ctrl", "MAPPO_ctde", "B4_central"]:
            x = m.loc[(sc, p)].values
            bs = [rng.choice(x, len(x)).mean() - rng.choice(base, len(base)).mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            r[p] = {"fark": round(float(x.mean() - base.mean()), 4), "alt": round(float(lo), 4), "ust": round(float(hi), 4)}
        x, y = m.loc[(sc, "MAPPO_ctde")].values, m.loc[(sc, "IPPO_ctrl")].values
        bs = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r["MAPPO_eksi_IPPO_ctrl"] = {"fark": round(float(x.mean() - y.mean()), 4), "alt": round(float(lo), 4), "ust": round(float(hi), 4)}
        out["senaryolar"][sc] = r
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for sc, r in out["senaryolar"].items():
        print(sc, {k: (v["fark"], v["alt"], v["ust"]) for k, v in r.items()})


if __name__ == "__main__":
    main()
