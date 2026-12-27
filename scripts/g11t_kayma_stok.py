"""Dağılım kaymasında 40, 60 ve 80 günlük kesintilerin maliyet ve stok sonuçlarını özetler.
Gün sonu stoklarını birim-gün, her iki stoku da tükenen firmaların sayısını firma-gün cinsinden toplar."""

from __future__ import annotations
import argparse, json, pathlib
import numpy as np
import pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

R = pathlib.Path(__file__).resolve().parents[1]
POL = ["B0_noop", "B2_greedy_substitute", "B5_esik_ikame"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    kok = R / a.kampanya
    out = {"uretici": "scripts/g11t_kayma_stok.py", "kampanya": a.kampanya, "k": a.k, "hucreler": {}}
    for dur in (40, 60, 80):
        hucre = f"k{a.k}_d{dur}"
        h = {}
        for pol in POL:
            x = pd.read_parquet(kok / "shift" / hucre / f"{pol}.parquet")
            z = np.load(kok / "shift" / hucre / f"traj_{pol}.npz")
            m, p = z["m1"].astype(float), z["p"].astype(float)
            stok = m[:, 1:, :] + p[:, 1:, :]
            sifir = ((m[:, 1:, :] == 0) & (p[:, 1:, :] == 0))
            bitis = np.array([(np.where(r)[0].max() + 1) if r.any() else 0 for r in z["disr"]])
            sonra = np.array([stok[n, b:, :].sum() for n, b in enumerate(bitis)])
            h[pol] = {"n": int(len(x)), "maliyet": float(x.cost.mean()), "ikame_birim": float(x.sub_units.mean()),
                      "stok_birim_gun": float(stok.sum(axis=(1, 2)).mean()),
                      "yeniden_baslama_sonrasi_stok_birim_gun": float(sonra.mean()),
                      "stoksuz_firma_gun": float(sifir.sum(axis=(1, 2)).mean()),
                      "yeniden_baslama_gunu_ort": float(bitis.mean()),
                      "yeniden_baslama_gunu_min": int(bitis.min()), "yeniden_baslama_gunu_max": int(bitis.max())}
        out["hucreler"][hucre] = h
    hedef = R / "data/reports" / kok.name / "kayma_stok.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for hucre, h in out["hucreler"].items():
        for pol, r in h.items():
            print(f"{hucre:7} {pol:22} maliyet {r['maliyet']:8.1f} ikame {r['ikame_birim']:6.1f} "
                  f"stok (birim-gün) {r['stok_birim_gun']:8.1f} yeniden başladıktan sonraki stok (birim-gün) {r['yeniden_baslama_sonrasi_stok_birim_gun']:7.1f} "
                  f"stoksuz firma-gün sayısı {r['stoksuz_firma_gun']:6.2f} ortalama yeniden başlama günü {r['yeniden_baslama_gunu_ort']:.1f} "
                  f"[{r['yeniden_baslama_gunu_min']}, {r['yeniden_baslama_gunu_max']}]")
    print(f"Yazıldı: {hedef}")


if __name__ == "__main__":
    main()
