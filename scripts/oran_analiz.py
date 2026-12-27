"""Her senaryo için seçilen öğrenme oranlarının maliyete etkisini raporlar.
Kural karşılaştırmasında hem eğitimleri hem gerçekleşmeleri, model karşılaştırmasında yalnız eğitimleri yeniden örnekler.
Yeni modelleri ve 0,001 öğrenme oranıyla eğitilen modelleri aynı gerçekleşmelerde karşılaştırır."""

import argparse, glob, json, pathlib, sys
import numpy as np, pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from g11_bolum4_veri import boot_iki_duzey, B, RNG
R = pathlib.Path(__file__).resolve().parents[1]; O = R / "data/reports/oran"
ap = argparse.ArgumentParser(); ap.add_argument("--ozet", required=True, help="0,001 öğrenme oranıyla eğitilen modellerin summary.parquet dosyası"); a = ap.parse_args()
C = ["scenario", "policy", "train_seed", "eval_seed", "cost"]
N = pd.concat([pd.read_parquet(f, columns=C) for d in ("eval", "exact") for f in sorted((R / "data/campaign/oran2" / d).glob("*/*.parquet"))], ignore_index=True)
E = pd.read_parquet(a.ozet, columns=C)
# Deterministik senaryolarda tüm gerçekleşmeler aynı olduğu için tek sütun yeterlidir.
dt = E.scenario.str.startswith("det"); assert (E[dt].groupby(["scenario", "policy", "train_seed"]).cost.nunique() <= 1).all()
E = pd.concat([E[~dt], E[dt].groupby(["scenario", "policy", "train_seed"], as_index=False).cost.first().assign(eval_seed=0)], ignore_index=True)
S = json.loads((O / "secim.json").read_text(encoding="utf-8"))
SEN = ["emp", "poisson", "full", "tta14", "tta28", "det", "det_tta14", "det_tta28"]
Y = ["IPPO_local", "IPPO_shared", "MAPPO_ctde", "B4_central"]
rng = np.random.default_rng(RNG); out = {}
def mat(D, s, p):
    return D[(D.scenario == s) & (D.policy == p)].pivot_table(index="train_seed", columns="eval_seed", values="cost").sort_index(axis=1)
def ref(D, s, p):
    return D[(D.scenario == s) & (D.policy == p)].groupby("eval_seed").cost.mean().sort_index()
def ozet(M, kur, dp, b0):
    v = M.mean(axis=1).to_numpy(); m, l, h = boot_iki_duzey(M.to_numpy(), kur.to_numpy(), rng)
    return {"n": len(v), "ort": float(v.mean()), "medyan": float(np.median(v)), "en_iyi": float(v.min()), "en_kotu": float(v.max()),
            "kuraldan_dusuk": int((v < kur.mean() - 1e-9).sum()), "mudahalesiz": int((v >= .99 * b0).sum()),
            "dp_yuzde": None if dp is None else float(100 * (v.mean() / dp - 1)), "kural_fark": [m, l, h], "tohumlar": [round(float(x), 3) for x in v]}
for s in SEN:
    kur, kos, b0 = (ref(N, s, p) for p in ("B5_esik_ikame", "B2_greedy_substitute", "B0_noop"))
    ke = ref(E, s, "B5_esik_ikame"); assert len(ke) == len(kur) and abs(ke.mean() - kur.mean()) < 1e-6, (s, ke.mean(), kur.mean())
    dp = ref(N, s, "dp_rl"); dp = float(dp.mean()) if len(dp) else None
    r = out[s] = {"kural": float(kur.mean()), "kosulsuz": float(kos.mean()), "mudahalesiz": float(b0.mean()), "dp": dp, "yontem": {}}
    for y in Y:
        q = S[s][y]["secilen"]; Me = mat(E, s, y); x = r["yontem"][y] = {"oran": q, "oran_1e-3": ozet(Me, kur, dp, b0.mean())}
        if q != "1e-3":
            Mn = mat(N, s, f"{y}__lr{q}"); assert Mn.shape == (30, len(kur)) and list(Mn.columns) == list(Me.columns), (s, y, Mn.shape)
            x["secilen_oran"] = ozet(Mn, kur, dp, b0.mean())
            u, w = Mn.mean(axis=1).to_numpy(), Me.mean(axis=1).to_numpy()
            d = u[rng.integers(0, len(u), (B, len(u)))].mean(1) - w[rng.integers(0, len(w), (B, len(w)))].mean(1)
            x["fark"] = [float(u.mean() - w.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
(O / "sonuc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for s, r in out.items():
    print(f"\n{s}: ertelemeli ikame {r['kural']:.1f} koşulsuz ikame {r['kosulsuz']:.1f} kısıtlı DP {r['dp']}")
    for y, x in r["yontem"].items():
        for k in ("oran_1e-3", "secilen_oran"):
            if k in x:
                z = x[k]; print(f"  {y:12}{k} oran={'1e-3' if k=='oran_1e-3' else x['oran']} ortalama {z['ort']:.1f} medyan {z['medyan']:.1f} en iyi {z['en_iyi']:.1f} kuraldan daha düşük maliyetli modeller {z['kuraldan_dusuk']}/{z['n']} müdahalesiz politikanın maliyetinin en az %99’una ulaşan modeller {z['mudahalesiz']} kurala göre maliyet farkı {z['kural_fark'][0]:+.1f} [{z['kural_fark'][1]:.1f};{z['kural_fark'][2]:.1f}]", (f"önceki öğrenme oranına göre fark {x['fark'][0]:+.1f} [{x['fark'][1]:.1f};{x['fark'][2]:.1f}]" if k == "secilen_oran" else ""))
