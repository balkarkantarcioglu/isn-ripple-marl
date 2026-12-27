"""İki değerlendirme kümesinde paylaşımın payını ve istek sırasının etkisini ölçer.
İlk küme 0 ile 299, ikinci küme 700000 ile 700299 arasındaki tohumları kapsar."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
KUME = {"0_299": "g10", "700000_700299": "g10_700"}
PAY_SEN = ["emp", "partial", "poisson", "full", "hard1", "hard2", "hard3"]
SIRA_SEN = [("hard1", "B2_greedy_substitute"), ("hard2", "B2_greedy_substitute"), ("hard3", "B2_greedy_substitute"),
            ("poisson", "B1_kural"), ("full", "B1_kural"), ("emp", "B1_kural")]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "data" / "reports" / "g11t" / "paylasim_sira_iki_kume.json"))
    a = ap.parse_args()
    import run_campaign as RC
    import paylasim_payi_senaryolar as PP
    out = {"uretici": "scripts/g11_paylasim_sira_iki_kume.py", "n": a.n, "kumeler": {}}
    spec = {k: RC.load_spec(str(ROOT / "configs" / "campaign" / f"{ad}.yaml")) for k, ad in KUME.items()}
    for k, sp in spec.items():  # Paylaşımın payı, istek sırasını değiştiren modül yüklenmeden önce ölçülür.
        seeds = [int(s) for s in sp["eval_seeds"][: a.n]]
        r = {}
        for key in PAY_SEN:
            cfg = RC.scenario_config(sp, next(s for s in sp["scenarios"] if s["key"] == key))
            f1, m1 = RC._ref_policy("B1_kural"); f2, m2 = RC._ref_policy("B2_greedy_substitute")
            b1 = np.array([PP.kos(cfg, f1, s, m1) for s in seeds]); b2 = np.array([PP.kos(cfg, f2, s, m2) for s in seeds])
            fark = b1[:, 0] - b2[:, 0]
            r[key] = {"paylasim_payi_yuzde": float(100 * b1[:, 1].sum() / max((b1[:, 1] + b1[:, 2]).sum(), 1e-12)),
                      "paylasim_birim_ort": float(b1[:, 1].mean()), "paylasimli_gerceklesme": int((b1[:, 1] > 0).sum()),
                      "b1_maliyet": float(b1[:, 0].mean()), "b2_maliyet": float(b2[:, 0].mean()),
                      "b1_eksi_b2": float(fark.mean()), "b1_eksi_b2_yuzde": float(100 * fark.mean() / b2[:, 0].mean())}
        out["kumeler"][k] = {"spec": f"configs/campaign/{KUME[k]}.yaml", "cekilis": [seeds[0], seeds[-1]], "paylasim": r}
    import istek_sirasi_etkisi as IS
    for k, sp in spec.items():
        seeds = [int(s) for s in sp["eval_seeds"][: a.n]]
        r = {}
        for key, pol in SIRA_SEN:
            cfg = RC.scenario_config(sp, next(s for s in sp["scenarios"] if s["key"] == key))
            fn, man = RC._ref_policy(pol); d = {}
            for ters in (False, True):
                IS.TERS["on"] = ters
                d[ters] = np.array([RC._episode_parallel(cfg, fn, s, "local", man)["cost"] for s in seeds])
            IS.TERS["on"] = False
            f = d[True] - d[False]
            r[key] = {"politika": pol, "maliyet_olagan": float(d[False].mean()), "maliyet_ters": float(d[True].mean()),
                      "fark_ort": float(f.mean()), "fark_se": float(f.std(ddof=1) / np.sqrt(len(f))),
                      "fark_binde": float(1000 * f.mean() / d[False].mean()),
                      "farkli_gerceklesme": int(np.count_nonzero(np.abs(f) > 1e-9)), "fark_mutlak_max": float(np.abs(f).max())}
        out["kumeler"][k]["sira"] = r
    yol = pathlib.Path(a.out); yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# İki talep gerçekleşmesi kümesinde paylaşımın payı ve istek sırasının etkisi (`scripts/g11_paylasim_sira_iki_kume.py`)", "",
          "## Paylaşım öncelikli kural ile koşulsuz ikamenin karşılaştırılması", "",
          "| Küme | Senaryo | Paylaşımın payı (%) | Paylaşım yapılan gerçekleşme sayısı | Paylaşım öncelikli kuralın maliyeti | Koşulsuz ikame maliyeti | Maliyet farkı (kural − koşulsuz ikame) | Koşulsuz ikameye göre fark (%) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in out["kumeler"].items():
        for key, x in v["paylasim"].items():
            md.append(f"| {k} | {key} | {x['paylasim_payi_yuzde']:.2f} | {x['paylasimli_gerceklesme']} | {x['b1_maliyet']:.2f} | {x['b2_maliyet']:.2f} | {x['b1_eksi_b2']:.2f} | {x['b1_eksi_b2_yuzde']:.2f} |")
    md += ["", "## Aynı talep gerçekleşmesinde istek sırasının maliyete etkisi (ters sıra − olağan sıra)", "",
           "| Küme | Senaryo | Politika | Olağan sırada maliyet | Ortalama fark | Standart hata | Olağan sıraya göre fark (binde) | Maliyetin değiştiği gerçekleşme sayısı | En büyük mutlak fark |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in out["kumeler"].items():
        for key, x in v["sira"].items():
            md.append(f"| {k} | {key} | {x['politika']} | {x['maliyet_olagan']:.2f} | {x['fark_ort']:.2f} | {x['fark_se']:.2f} | {x['fark_binde']:.2f} | {x['farkli_gerceklesme']} | {x['fark_mutlak_max']:.0f} |")
    yol.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
