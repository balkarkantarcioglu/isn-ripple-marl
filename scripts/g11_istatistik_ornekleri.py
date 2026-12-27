"""Ana senaryoda model maliyetlerinin dağılımını inceler ve eşli Wilcoxon testlerini özetler.
Deterministik senaryolarda talep gerçekleşmesi tek olduğundan bu senaryoları testlere katmaz."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
def holm(p: list[float]) -> list[float]:
    """Holm düzeltmesini uygular ve p değerlerini giriş sırasıyla döndürür."""
    m = len(p)
    sira = sorted(range(m), key=lambda i: p[i])
    out, en = [0.0] * m, 0.0
    for j, i in enumerate(sira):
        en = max(en, min(1.0, (m - j) * p[i]))
        out[i] = en
    return out


KURAL = ["B0_noop", "B1_kural", "B2_greedy_substitute", "B5_esik_ikame", "B6_esik_hiyerarsi"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--out", default="data/reports/g11t/istatistik_ornekleri.json")
    ap.add_argument("--esik", type=float, default=100.0, help="Medyanı belirtilen değerden daha fazla aşan maliyetler aralığın dışında sayılır.")
    a = ap.parse_args()
    d = pd.read_parquet(pathlib.Path(a.kampanya) / "summary.parquet",
                        columns=["scenario", "policy", "kind", "train_seed", "eval_seed", "cost"])
    m = d[(d.scenario == "emp") & (d.policy == "IPPO_shared")].groupby("train_seed").cost.mean().values
    ic = np.sort(m[m <= np.median(m) + a.esik]); dis = np.sort(m[m > np.median(m) + a.esik])
    rng = np.random.default_rng(20261126)
    bs = [rng.choice(ic, len(ic)).mean() for _ in range(2000)]
    ps, ad, atla, det, en = [], [], [], [], (None, None, -1.0)
    for sc in sorted(d.scenario.unique()):
        x = d[d.scenario == sc]
        dp = x[(x.kind == "exact") & (x.policy == "dp_rl")].set_index("eval_seed").cost
        if len(dp) < 300:
            atla.append(sc); continue
        ref = {r: x[(x.kind == "ref") & (x.policy == r)].set_index("eval_seed").cost.reindex(dp.index) for r in KURAL}
        if dp.nunique() == 1 and all(c.nunique() == 1 for c in ref.values()):
            det.append(sc); continue  # Tek talep gerçekleşmesiyle eşli test yapılmaz.
        for r in KURAL:
            c = ref[r]
            if ((c - dp) == 0).all():
                atla.append(f"{sc}:{r}"); continue
            ps.append(float(wilcoxon(c, dp).pvalue)); ad.append((sc, r))
            if ps[-1] > en[2]:
                en = (sc, r, ps[-1])
    out = {"uretici": "scripts/g11_istatistik_ornekleri.py",
           "ippo_paylasimli_emp": {"bant_n": int(len(ic)), "bant_alt": round(float(ic.min()), 2),
                                    "bant_ust": round(float(ic.max()), 2), "disarida": [round(float(v), 2) for v in dis],
                                    "disarida_bant_ustune_uzaklik": [round(float(v - ic.max()), 1) for v in dis],
                                    "bant_aralik": [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]},
           "wilcoxon": {"test_sayisi": len(ps), "en_buyuk_p": (max(ps) if ps else None),
                        "en_buyuk_p_senaryo": en[0], "en_buyuk_p_kural": en[1],
                        "deterministik_test_yapilmayan": det, "atlanan": atla}}
    ph = holm(ps)
    out["holm"] = {"yontem": "Holm-Bonferroni, ailenin bütün testleri birlikte", "test_sayisi": len(ps),
                   "en_buyuk_p_holm": (max(ph) if ph else None),
                   "anlamli_005": int(sum(v < 0.05 for v in ph)),
                   "testler": [{"senaryo": s_, "kural": r_, "p": p_, "p_holm": h_}
                               for (s_, r_), p_, h_ in zip(ad, ps, ph)]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
