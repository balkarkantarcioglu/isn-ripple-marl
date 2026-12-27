"""Uyum süresi senaryolarında dağıtık modelleri stoklarına, isteklerine ve maliyetlerine göre sınıflandırır.
Önce günlük stokları müdahalesiz politika ve koşulsuz ikameyle karşılaştırır.
`tek_istek` sınıfında firma ve bölüm çiftlerinin en az %99’unda tek istek, desteğin başladığı gün verilir.
Diğer modelleri ortalama maliyetlerine göre ertelemeli ikameyle karşılaştırır."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "src"), str(KOK / "experiments")]
from istek_gunu import istekler  # noqa: E402

YONTEMLER = ("IPPO_local", "IPPO_shared", "MAPPO_ctde")
KURAL, HEMEN, HIC = "B5_esik_ikame", "B2_greedy_substitute", "B0_noop"


def senaryo_olc(kok, senaryo, ilk_gun):
    d = pd.read_parquet(kok / "summary.parquet")
    d = d[d.scenario == senaryo]
    kural = float(d[d.policy == KURAL].cost.mean())
    iz = {p: np.load(kok / "traj" / senaryo / f"{p}.npz") for p in (HEMEN, HIC)}
    satir = []
    for p in YONTEMLER:
        for tohum, g in d[(d.policy == p) & (d.kind == "rl")].groupby("train_seed"):
            z = np.load(kok / "traj" / senaryo / f"{p}_s{int(tohum)}.npz")
            ayni = {k: all((z[a] == v[a]).all() for a in ("m1", "p")) for k, v in iz.items()}
            maliyet = float(g.cost.mean())
            if ayni[HIC]:
                sinif = "hic"
            elif ayni[HEMEN]:
                sinif = "hemen"
            else:
                r, E, N = istekler(z["m1"], np.where(np.arange(z["acts"].shape[1])[None, :, None] >= ilk_gun, z["acts"], 0), z["disr"])
                sayi = np.zeros((E, N), int)
                np.add.at(sayi, (r[:, 0], r[:, 2]), 1)
                ilkte = np.zeros((E, N), bool)
                ilkte[r[r[:, 1] == ilk_gun][:, 0], r[r[:, 1] == ilk_gun][:, 2]] = True
                tek = ((sayi == 1) & ilkte).mean() >= 0.99
                sinif = "tek_istek" if tek else "kural_alti" if maliyet < kural else "ara"
            satir.append({"yontem": p, "tohum": int(tohum), "maliyet": round(maliyet, 4), "sinif": sinif})
    t = pd.DataFrame(satir)
    return {
        "ertelemeli_ikame": round(kural, 4),
        "sinif_sayisi": t.sinif.value_counts().to_dict(),
        "sinif_yontem": {s: g.yontem.value_counts().to_dict() for s, g in t.groupby("sinif")},
        "sinif_maliyet": {s: [float(g.maliyet.min()), float(g.maliyet.max())] for s, g in t.groupby("sinif")},
        "kuraldan_dusuk": int((t.maliyet < kural).sum()),
        "modeller": satir,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kampanya", default="data/campaign/g11t")
    a.add_argument("--out", default="data/reports/g11t/uyum_siniflari.json")
    a = a.parse_args()
    s = {k: senaryo_olc(pathlib.Path(a.kampanya), k, g) for k, g in (("tta14", 72), ("tta28", 86))}
    pathlib.Path(a.out).write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n")
    for k, v in s.items():
        print(k, {x: y for x, y in v.items() if x != "modeller"})


if __name__ == "__main__":
    main()
