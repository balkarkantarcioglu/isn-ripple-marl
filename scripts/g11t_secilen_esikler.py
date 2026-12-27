"""Ertelemeli ikame için her senaryoda seçilen eşiği ve ayar sonuçlarını derler.
Ertelemeli ve koşulsuz ikamenin ortalama maliyetlerini yan yana verir."""

from __future__ import annotations
import argparse, json, pathlib, sys
import pandas as pd


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kok = pathlib.Path(a.kampanya)
    d = pd.read_parquet(kok / "summary.parquet", columns=["scenario", "policy", "kind", "esik_k", "cost", "sub_units"])
    d = d[d.kind == "ref"]
    out = {"uretici": "scripts/g11t_secilen_esikler.py", "kampanya": str(kok.as_posix()), "kural": "B5_esik_ikame",
           "kaynak": "summary.parquet esik_k; ayar: eval/<senaryo>/B5_esik_ikame_ayar.json", "senaryolar": {}}
    for sc, g in d.groupby("scenario"):
        b5 = g[g.policy == "B5_esik_ikame"]
        if b5.empty:
            continue
        k = sorted(b5.esik_k.dropna().astype(str).unique())
        b2 = g[g.policy == "B2_greedy_substitute"]
        r = {"secilen_esik": k[0] if len(k) == 1 else k,
             "ort_maliyet_B5": round(float(b5.cost.mean()), 4),
             "ort_maliyet_B2": round(float(b2.cost.mean()), 4) if not b2.empty else None,
             "ort_ikame_birimi_B5": round(float(pd.to_numeric(b5.sub_units, errors="coerce").mean()), 4)}
        ayar = kok / "eval" / sc / "B5_esik_ikame_ayar.json"
        if ayar.exists():
            j = json.loads(ayar.read_text(encoding="utf-8"))
            r["ayar_tohumlari"] = j.get("ayar_tohumlari")
            r["ayar_ortalamalari"] = j.get("ayar_ortalamalari")
        out["senaryolar"][sc] = r
    yol = pathlib.Path(a.out or f"data/reports/{kok.name}/secilen_esikler.json")
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for sc, r in out["senaryolar"].items():
        print(f"{sc:14} eşik {r['secilen_esik']!s:4} ertelemeli ikame maliyeti {r['ort_maliyet_B5']:.2f}  koşulsuz ikame maliyeti {r['ort_maliyet_B2']}")


if __name__ == "__main__":
    main()
