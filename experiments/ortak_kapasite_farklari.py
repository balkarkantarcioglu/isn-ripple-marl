"""Ortak kapasite senaryolarında politikaların maliyet farklarını ve %95 güven aralıklarını hesaplar.
Talep gerçekleşmelerini eşli, her yöntemin eğitim sonuçlarını ise ayrı ayrı yeniden örnekler."""

from __future__ import annotations
import json, multiprocessing as mp, pathlib
import numpy as np
import pandas as pd
import firma_esik_sinama as F
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

B, RNG = 10000, 20261126
SEEDS = list(range(700000, 700300))


def matris(kok, sc, p):
    d = pd.read_parquet(f"data/campaign/{kok}/summary.parquet", columns=["scenario", "policy", "kind", "train_seed", "eval_seed", "cost"],
                        filters=[("scenario", "==", sc), ("policy", "==", p)])
    M = d.pivot(index="train_seed", columns="eval_seed", values="cost")[SEEDS].to_numpy()
    assert not np.isnan(M).any() and M.shape in ((30, 300), (1, 300)), (sc, p, M.shape)
    return M


def agirlik(rng, n):
    return rng.multinomial(n, np.full(n, 1 / n), size=B) / n


def fark(X, Y, rng):
    e = agirlik(rng, X.shape[1])
    f = lambda M: ((agirlik(rng, len(M)) @ M) * e).sum(1)
    lo, hi = np.percentile(f(X) - f(Y), [2.5, 97.5])
    return {"fark": round(float(X.mean() - Y.mean()), 1), "alt": round(float(lo), 1), "ust": round(float(hi), 1),
            "ayirt": bool(lo > 0 or hi < 0)}


def main():
    rng = np.random.default_rng(RNG)
    isler = [(sc, F.SECILEN[sc][0], SEEDS[i::4]) for sc in F.SECILEN for i in range(4)]
    with mp.get_context("spawn").Pool(4) as h:
        ham = h.map(F._is, isler, chunksize=1)
    out = {"uretici": "experiments/ortak_kapasite_farklari.py", "cekilis": B, "tohum": RNG, "senaryolar": {}}
    for sc in F.SECILEN:
        m = {s: c for a, _, r in ham if a == sc for s, c in r}
        A = np.array([[m[s] for s in SEEDS]])
        K = matris("g11t", sc, "B5_esik_ikame")
        X = {p: matris("g11t", sc, p) for p in ("B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde")}
        G = {p + "_gozlemli": matris("g11bt", sc, p) for p in ("IPPO_local", "IPPO_shared")}
        out["senaryolar"][sc] = {
            "firmaya_ayri_ort": round(float(A.mean()), 1),
            "ertelemeliye_gore": {p: fark(M, K, rng) for p, M in {**X, **G}.items()},
            "firmaya_ayriya_gore": {p: fark(M, A, rng) for p, M in {**X, **G}.items()},
            "merkeziye_gore": {p: fark(M, X["B4_central"], rng) for p, M in G.items()}}
    pathlib.Path("data/reports/g11t/ortak_kapasite_farklari.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for sc, r in out["senaryolar"].items():
        for k, v in r.items():
            print(sc, k, v if not isinstance(v, dict) else "")
            if isinstance(v, dict):
                for p, z in v.items():
                    print("   ", p, z["fark"], [z["alt"], z["ust"]], "*" if z["ayirt"] else "")


if __name__ == "__main__":
    main()
