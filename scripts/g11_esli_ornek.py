"""Ana senaryoda eşli maliyet farklarını hesaplar.
Koşulsuz ikameyi ve yerel IPPO modellerinin ortalamasını aynı gerçekleşmelerde ertelemeli ikameyle karşılaştırır."""

from __future__ import annotations
import argparse, json, pathlib
import numpy as np, pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")


def maliyet(p):
    d = pd.read_parquet(p)
    kol = [c for c in ("cost", "maliyet", "total_cost", "episode_cost") if c in d.columns][0]
    tk = [c for c in ("eval_seed", "seed", "tohum") if c in d.columns][0]
    return d.groupby(tk)[kol].sum() if d[tk].duplicated().any() else d.set_index(tk)[kol]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/campaign/g11t/eval/emp")
    ap.add_argument("--out", default="data/reports/g11t/esli_ornek.json")
    a = ap.parse_args(); E = pathlib.Path(a.eval)
    B2 = maliyet(E / "B2_greedy_substitute.parquet"); B5 = maliyet(E / "B5_esik_ikame.parquet")
    IL = pd.concat([maliyet(E / f"IPPO_local_s{i}.parquet") for i in range(30)], axis=1).mean(axis=1)
    idx = B5.index.intersection(B2.index).intersection(IL.index); B2, B5, IL = B2[idx], B5[idx], IL[idx]
    def ozet(x, y):
        f = x - y
        return {"ss_a": float(x.std(ddof=1)), "ss_b": float(y.std(ddof=1)), "rho": float(np.corrcoef(x, y)[0, 1]),
                "ss_fark": float(f.std(ddof=1)), "ort_fark": float(f.mean()), "n_pozitif": int((f > 0).sum()),
                "n_negatif": int((f < 0).sum()), "n": int(len(f))}
    R = {"n_gerceklesme": int(len(idx)), "B5_min": float(B5.min()), "B5_max": float(B5.max()),
         "B2_eksi_B5": ozet(B2, B5), "IPPOyerel_eksi_B5": ozet(IL, B5)}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
