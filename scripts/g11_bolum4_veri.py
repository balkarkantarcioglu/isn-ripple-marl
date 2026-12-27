"""Kampanya sonuçlarından her senaryo için maliyet özetleri çıkarır.
Her modelin değerlendirme maliyetlerinin ortalamasını alır ve bu ortalamaları modeller üzerinden özetler.
İkame kapasitesi ortak olduğunda karşılaştırmada ortak kısıtlı DP'yi kullanır."""

from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OGRENEN = ["IPPO_local", "IPPO_shared", "IPPO_ctrl", "MAPPO_ctde", "B4_central"]
KURAL = {"B0_noop": "B0", "B1_kural": "B1", "B2_greedy_substitute": "B2",
         "B5_esik_ikame": "B5", "B6_esik_hiyerarsi": "B6"}
KESIN = {"dp_rl": "dp_rl", "dp_serbest_o": "dp_serbest", "oracle": "oracle"}
AD = {"IPPO_local": "IPPO-yerel", "IPPO_shared": "IPPO-paylaşımlı", "IPPO_ctrl": "IPPO-denetim",
      "MAPPO_ctde": "MAPPO", "B4_central": "Merkezi ajan", "B0": "Müdahalesiz politika",
      "B1": "Paylaşım öncelikli kural", "B2": "Koşulsuz ikame", "B5": "Ertelemeli ikame",
      "B6": "Eşikli paylaşım öncelikli kural", "dp_rl": "Kısıtlı DP",
      "dp_serbest": "Serbest DP", "oracle": "Planlayıcı"}
B = 2000
RNG = 20261126


def oku_g11(kok: pathlib.Path) -> pd.DataFrame:
    cols = ["scenario", "policy", "kind", "train_seed", "eval_seed", "cost"]
    s = kok / "summary.parquet"
    if s.exists():
        d = pd.read_parquet(s, columns=cols)
        return d[d.kind.isin(["rl", "ref"])].reset_index(drop=True)
    parcalar = []
    for f in sorted(glob.glob(str(kok / "eval" / "*" / "*.parquet"))):
        x = pd.read_parquet(f)
        keep = [c for c in cols if c in x.columns]
        parcalar.append(x[keep])
    d = pd.concat(parcalar, ignore_index=True)
    if "kind" not in d.columns:
        d["kind"] = np.where(d.policy.isin(OGRENEN), "rl", "ref")
    return d


def oku_kesin(f: pathlib.Path) -> pd.DataFrame:
    d = pd.read_parquet(f, columns=["scenario", "policy", "kind", "eval_seed", "cost"])
    d = d[(d.kind == "exact") & d.policy.isin(KESIN)].copy()
    d["policy"] = d.policy.map(KESIN)
    return d


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - hw), min(1.0, mid + hw))


def boot_tohum(v: np.ndarray, rng) -> tuple[float, float]:
    if len(v) < 2:
        return (float(v.mean()), float(v.mean()))
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def boot_iki_duzey(M: np.ndarray, ref: np.ndarray, rng) -> tuple[float, float, float]:
    """Eğitim tohumlarını ve değerlendirme gerçekleşmelerini ayrı ayrı yeniden örnekleyerek eşli maliyet farkının ortalamasını ve %95 güven aralığını hesaplar."""
    D = M - ref[None, :]
    nt, ne = D.shape
    out = np.empty(B)
    for b in range(B):
        ti = rng.integers(0, nt, nt)
        ei = rng.integers(0, ne, ne)
        out[b] = D[np.ix_(ti, ei)].mean()
    return (float(D.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def senaryo(key: str, G: pd.DataFrame, K: pd.DataFrame, rng) -> dict:
    g = G[G.scenario == key]
    k = K[K.scenario == key]
    ev = np.sort(g.eval_seed.unique())
    r: dict = {"key": key, "n_cekilis": int(len(ev)), "kural": {}, "kesin": {}, "ogrenen": {}}
    seri = {}
    for pol, kisa in KURAL.items():
        x = g[g.policy == pol].groupby("eval_seed")["cost"].mean().reindex(ev)
        if x.notna().all() and len(x):
            r["kural"][kisa] = float(x.mean())
            seri[kisa] = x.to_numpy()
    for pol in ["dp_rl", "dp_serbest", "oracle"]:
        x = k[k.policy == pol]
        if len(x) == 0:
            continue
        if len(x) == 1:                    # Deterministik senaryoda tek gerçekleşme yeterlidir.
            r["kesin"][pol] = float(x.cost.iloc[0])
            seri[pol] = np.full(len(ev), float(x.cost.iloc[0]))
            continue
        x = x.groupby("eval_seed")["cost"].mean().reindex(ev)
        if x.notna().all():
            r["kesin"][pol] = float(x.mean())
            seri[pol] = x.to_numpy()
    dp = r["kesin"].get("dp_rl")
    b0 = r["kural"].get("B0")
    for pol in OGRENEN:
        x = g[g.policy == pol]
        if len(x) == 0:
            continue
        M = x.pivot_table(index="train_seed", columns="eval_seed", values="cost").reindex(columns=ev)
        M = M.dropna(axis=0, how="any")
        v = M.mean(axis=1).to_numpy()
        lo, hi = boot_tohum(v, rng)
        o = {"n": int(len(v)), "ort": float(v.mean()), "bs_lo": lo, "bs_hi": hi,
             "yari_genislik_yuzde": float(100 * (hi - lo) / 2 / v.mean()),
             "medyan": float(np.median(v)), "en_iyi": float(v.min()), "en_kotu": float(v.max()),
             "tohumlar": [float(t) for t in v]}
        if dp is not None:
            o["dp_uzaklik_yuzde"] = float(100 * (v.mean() - dp) / dp)
            for esik in (1, 2):
                kk = int((v <= dp * (1 + esik / 100)).sum())
                wl, wh = wilson(kk, len(v))
                o[f"dp_{esik}"] = {"k": kk, "oran": kk / len(v), "wilson": [wl, wh]}
        if b0 is not None:
            o["mudahalesiz_duzeyde"] = int((v >= 0.99 * b0).sum())
        o["fark"] = {}
        for kar in ("dp_rl", "B5", "B2"):
            if kar in seri:
                m, l, h = boot_iki_duzey(M.to_numpy(), seri[kar], rng)
                o["fark"][kar] = {"ort": m, "lo": l, "hi": h}
        r["ogrenen"][pol] = o
    return r


def c(x, nd=1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return (f"{x:,.{nd}f}" if abs(x) >= 9999.5 else f"{x:.{nd}f}").replace(",", " ").replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--g11", default="data/campaign/g11")
    ap.add_argument("--g10", default="data/campaign/g10/summary.parquet")
    ap.add_argument("--spec", default="configs/campaign/g11.yaml")
    ap.add_argument("--out", default="data/reports/g11")
    ap.add_argument("--kesin", default=None, help="Kesin çözümleri içeren özet dosyasını belirtin (ör. g11t). Varsayılan olarak --g10 ile belirtilen dosya kullanılır.")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load(pathlib.Path(a.spec).read_text(encoding="utf-8"))
    G = oku_g11(pathlib.Path(a.g11))
    K = oku_kesin(pathlib.Path(a.kesin or a.g10))
    rng = np.random.default_rng(RNG)
    sonuc = {"uretici": "scripts/g11_bolum4_veri.py", "bootstrap": B, "tohum": RNG, "senaryolar": {}}
    eksik = []
    anahtarlar = [(sc["key"], sc.get("label", sc["key"])) for sc in spec["scenarios"]]
    sh = spec.get("shift") or {}
    for k_ in sh.get("k_grid", []):
        for d_ in sh.get("dur_grid", []):
            anahtarlar.append((f"shift_k{k_}_d{d_}", f"Dağılım kayması, k = {k_}, kesinti {d_} gün"))
    for key, etiket in anahtarlar:
        if not (G.scenario == key).any():
            eksik.append(key)
            continue
        r = senaryo(key, G, K, rng)
        r["etiket"] = etiket
        sonuc["senaryolar"][key] = r
    sonuc["eksik_senaryo"] = eksik
    (out / "bolum4_veri.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(sonuc['senaryolar'])} senaryo yazıldı. Eksik senaryolar: {eksik}")
    for k, r in sonuc["senaryolar"].items():
        dp = r["kesin"].get("dp_rl")
        best = min(r["ogrenen"].items(), key=lambda t: t[1]["ort"]) if r["ogrenen"] else None
        print(f"  {k:10} kısıtlı DP {c(dp)}  ertelemeli ikame {c(r['kural'].get('B5'))}  koşulsuz ikame {c(r['kural'].get('B2'))}"
              + (f"  en iyi öğrenen {AD[best[0]]} {c(best[1]['ort'])}" if best else ""))


if __name__ == "__main__":
    main()
