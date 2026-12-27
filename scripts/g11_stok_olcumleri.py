"""Kesinti başlangıcından itibaren taşınan stoku ve stoksuz firma-gün sayısını hesaplar.
Her iki stok da gün sonunda sıfırsa o firma için bir stoksuz gün sayar.
Taşınan stoku üç firmanın malzeme ve ürün stoklarını toplayarak birim-gün cinsinden ölçer."""

from __future__ import annotations
import argparse, glob, json, pathlib, re
import numpy as np
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

PENCERE = slice(59, 121)  # Yörüngedeki 59 ile 120 arasındaki noktalar 58 ile 119 arasındaki günlerin sonunu gösterir.


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--senaryo", default="emp")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"uretici": "scripts/g11_stok_olcumleri.py", "senaryo": a.senaryo,
           "pencere": "58..119. günlerin sonu (yörünge noktaları 59..120)", "politikalar": {}}
    for f in sorted(glob.glob(f"{a.kampanya}/traj/{a.senaryo}/*.npz")):
        z = np.load(f)
        top = (z["m1"][:, PENCERE, :] + z["p"][:, PENCERE, :]).astype(float)
        stok = top.sum(axis=(1, 2))
        stoksuz = (top == 0).sum(axis=(1, 2))
        pol = re.sub(r"_s\d+$", "", pathlib.Path(f).stem)
        out["politikalar"].setdefault(pol, []).append({"stok_gun": float(stok.mean()), "stoksuz_firma_gun": float(stoksuz.mean())})
    ozet = {p: {"stok_gun": float(np.mean([x["stok_gun"] for x in v])),
                "stoksuz_firma_gun": float(np.mean([x["stoksuz_firma_gun"] for x in v])), "n_model": len(v)}
            for p, v in out["politikalar"].items()}
    out["ozet"] = ozet
    path = pathlib.Path(a.out or f"data/reports/{pathlib.Path(a.kampanya).name}/stok_olcumleri_{a.senaryo}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for p, v in ozet.items():
        print(p, round(v["stok_gun"], 1), round(v["stoksuz_firma_gun"], 1), v["n_model"])


if __name__ == "__main__":
    main()
