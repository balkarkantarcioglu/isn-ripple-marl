"""Ortak ikame kapasitesi sınırlıyken hiç malzeme teslim edilmeyen isteklerin oranını hesaplar.
Kayıtlı eylemleri aynı siparişlerle yeniden uygular ve maliyeti kayıtlarla karşılaştırır."""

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
sys.path[:0] = [str(KOK / "src"), str(KOK / "experiments"), str(KOK)]

import isn_ripple.baselines.dp_joint as J  # noqa: E402
import sinirli_kapasite as M  # noqa: E402
from isn_ripple.baselines.dp_rl_space import SUBSTITUTE  # noqa: E402

POLITIKALAR = {
    "g11t": ["B5_esik_ikame", "B2_greedy_substitute", "B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde"],
    "g11bt": ["IPPO_local", "IPPO_shared", "IPPO_ctrl"],
}
BEKLE = next(a for a in range(5) if a != SUBSTITUTE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--senaryo", required=True)
    ap.add_argument("--kampanya", default="data/campaign")
    ap.add_argument("--out", default="data/reports/g11t")
    a = ap.parse_args()
    kok = pathlib.Path(a.kampanya)
    spec, cfg = M._spec_cfg(a.senaryo)
    tohum = list(spec["eval_seeds"])
    res = J.solve_dp_rl_joint(cfg)
    durum: dict = {}

    def kayittan(r, t, b, firms):
        if t == 0:
            durum["e"] = durum.get("e", -1) + 1
        return tuple(SUBSTITUTE if x == 3 else BEKLE for x in durum["A"][durum["e"], t])

    J._lookup_action = kayittan
    satir = []
    for kamp, pols in POLITIKALAR.items():
        ozet = pd.read_parquet(kok / kamp / "summary.parquet")
        ozet = ozet[ozet.scenario == a.senaryo]
        dizin = kok / kamp / "traj" / a.senaryo
        for p in pols:
            for f in sorted(dizin.glob(p + "_s[0-9]*.npz")) or sorted(dizin.glob(p + ".npz")):
                z = np.load(f)
                assert list(z["eval_seeds"]) == tohum, f
                durum.clear()
                durum["A"] = z["acts"]
                o = M._anatomi_ozet(M._anatomi_sur(res, cfg, tohum), len(tohum), res.budget)
                ts = f.stem.rsplit("_s", 1)[-1]
                g = ozet[ozet.policy == p]
                if ts.isdigit():
                    g = g[g.train_seed == int(ts)]
                assert abs(o["maliyet_ort"] - g.cost.mean()) < 1e-6, (f, o["maliyet_ort"], g.cost.mean())
                satir.append({"kampanya": kamp, "politika": p, "maliyet": o["maliyet_ort"],
                              "istek": sum(o["istek_sayisi_firma_bolum_basina"]),
                              "bos_pay": o["varis_turu_payi"]["sifir"], "teslim": o["teslim_bolum_basina"]})
    d = pd.DataFrame(satir)
    out = {"uretici": "experiments/bos_istek.py", "senaryo": a.senaryo, "politikalar": {}, "gozlem_farki": {}}
    for (k, p), g in d.groupby(["kampanya", "politika"], sort=False):
        out["politikalar"][f"{k}/{p}"] = {"model": len(g), **{c: round(float(g[c].mean()), 4) for c in ("maliyet", "istek", "bos_pay", "teslim")}}
    rng = np.random.default_rng(1)
    for p in ("IPPO_local", "IPPO_shared"):
        x, y = (d[(d.kampanya == k) & (d.politika == p)].bos_pay.values for k in ("g11bt", "g11t"))
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]  # Hiç istek vermeyen modellerde oran tanımsızdır.
        b = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(2000)]
        alt, ust = np.percentile(b, [2.5, 97.5])
        out["gozlem_farki"][p] = {"fark": round(float(x.mean() - y.mean()), 4), "alt": round(float(alt), 4), "ust": round(float(ust), 4)}
    pathlib.Path(a.out, f"bos_istek_{a.senaryo}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
