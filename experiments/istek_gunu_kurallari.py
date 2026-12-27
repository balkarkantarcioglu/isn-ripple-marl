"""Sipariş gününü gözeten ertelemeli ikame kurallarını karşılaştırır.
Üç günlük dönemde her günün ayrı bir eşiği vardır. Eşik olarak −1 seçilen günlerde firma ikame istemez.
Eşikleri ayar verileriyle seçer ve maliyeti ayrı bir veri kümesinde ölçer."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import pathlib
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "src"), str(KOK / "experiments"), str(KOK / "scripts")]
ESIKLER = (-1, 0, 1, 2, 3, 4)
YONTEMLER = ("IPPO_local", "MAPPO_ctde", "IPPO_shared")


def calistir(a):
    ks, kume = a
    import olcum_ortak as O
    import run_campaign as RC
    from dp_rl_politika_yapisi import faz_esik_policy

    cfg, ayar, deger = O.senaryo_cfg("emp")
    fn = faz_esik_policy(ks)
    return ks, [float(RC._episode_parallel(cfg, fn, s, "local", True)["cost"]) for s in (ayar if kume == "ayar" else deger)]


def main():
    import pandas as pd
    from g11_bolum4_veri import RNG, boot_iki_duzey

    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t/summary.parquet")
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--out", default="data/reports/g11t/istek_gunu_kurallari.json")
    a = ap.parse_args()
    izgara = list(itertools.product(ESIKLER, repeat=3))
    with mp.get_context("spawn").Pool(a.isci) as h:
        ayar = {k: float(np.mean(c)) for k, c in h.map(calistir, [(k, "ayar") for k in izgara], chunksize=4)}
        tek = min(((-1, -1, k) for k in ESIKLER), key=ayar.get)
        en = min(ayar.values())
        # En düşük maliyetten farkı 1e-9 değerinin altında kalan ilk eşik üçlüsü seçilir.
        gun = min(k for k in izgara if ayar[k] - en < 1e-9)
        ert = min(((k, k, k) for k in ESIKLER), key=ayar.get)
        olc = dict(h.map(calistir, [(k, "deger") for k in dict.fromkeys((ert, tek, gun))]))
    d = pd.read_parquet(a.kampanya, columns=["scenario", "policy", "train_seed", "mode", "eval_seed", "cost"],
                        filters=[("scenario", "==", "emp"), ("mode", "==", "empirical")])
    r = {}
    for ad, k in (("ertelemeli_ikame", ert), ("tek_esik", tek), ("gune_gore", gun)):
        c = np.array(olc[k])
        r[ad] = {"esikler_gun_mod3": list(k), "ayar_maliyeti": ayar[k], "maliyet": float(c.mean()), "yontem_eksi_kural": {}}
        for p in YONTEMLER:
            M = d[d.policy == p].pivot(index="train_seed", columns="eval_seed", values="cost").sort_index(axis=1).to_numpy()
            assert M.shape == (30, 300), M.shape
            f, lo, hi = boot_iki_duzey(M, c, np.random.default_rng(RNG))
            r[ad]["yontem_eksi_kural"][p] = {"fark": f, "ga95": [lo, hi], "daha_dusuk_model": int((M.mean(1) < c.mean()).sum())}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
