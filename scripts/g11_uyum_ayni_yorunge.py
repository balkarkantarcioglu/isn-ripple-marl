"""Uyum süresi senaryolarında dağıtık ajanları bekleme ve koşulsuz ikame politikalarıyla karşılaştırır.
Ortalama maliyeti kuralın maliyetinden en fazla %1 sapan modellerin stoklarını inceler.
Yörüngelerin eşit sayılması için her gerçekleşmede tüm malzeme ve ürün stokları aynı olmalıdır."""

from __future__ import annotations
import argparse, json, pathlib, re, sys
import numpy as np
import pandas as pd

DAGITIK = ["IPPO_local", "IPPO_ctrl", "MAPPO_ctde", "IPPO_shared"]
AD = {"IPPO_local": "IPPO-yerel", "IPPO_ctrl": "IPPO-denetim", "MAPPO_ctde": "MAPPO", "IPPO_shared": "IPPO-paylaşımlı"}
KURAL = {"bekleme": "B0_noop", "kosulsuz_ikame": "B2_greedy_substitute"}
IKAME = 3


def senaryo(kok: pathlib.Path, d: pd.DataFrame, sc: str, kesinti_gunu: int, kesinti_suresi: int) -> dict:
    uyum = int(re.search(r"tta(\d+)", sc).group(1))
    ilk, son = kesinti_gunu + uyum, kesinti_gunu + kesinti_suresi  # İlk ve son gün aralığa dahildir.
    x = d[d.scenario == sc]
    ref = {k: x[x.policy == p].set_index("eval_seed").sort_index() for k, p in KURAL.items()}
    tr = {k: np.load(kok / "traj" / sc / f"{p}.npz") for k, p in KURAL.items()}
    seeds = ref["bekleme"].index
    assert list(tr["bekleme"]["eval_seeds"]) == list(seeds) == list(ref["kosulsuz_ikame"].index)
    ayr = ((tr["kosulsuz_ikame"]["m1"] != tr["bekleme"]["m1"]) | (tr["kosulsuz_ikame"]["p"] != tr["bekleme"]["p"])).any(axis=2)
    ilk_ayr = ayr.argmax(axis=1)
    out = {"uyum_suresi": uyum, "karar_gunleri": [ilk, son], "n_gerceklesme": int(len(seeds)),
           "kural_ort": {k: float(v.cost.mean()) for k, v in ref.items()},
           "kosulsuz_ikamenin_beklemeden_ilk_ayrildigi_nokta": [int(ilk_ayr.min()), int(ilk_ayr.max())],
           "n_model": 0, "sayim": {}, "modeller": []}
    say = {k: {"yuzde1_yakin": 0, "ayni_yorunge": 0, "ayni_maliyet_her_gerceklesmede": 0,
               "yontem": {p: {"yuzde1_yakin": 0, "ayni_yorunge": 0} for p in DAGITIK}} for k in KURAL}
    for p in DAGITIK:
        for s, g in x[(x.policy == p) & (x.kind == "rl")].groupby("train_seed"):
            g = g.set_index("eval_seed").reindex(seeds)
            out["n_model"] += 1
            for k in KURAL:
                r = ref[k]
                if abs(g.cost.mean() - r.cost.mean()) > 0.01 * r.cost.mean():
                    continue
                z = np.load(kok / "traj" / sc / f"{p}_s{int(s)}.npz")
                assert list(z["eval_seeds"]) == list(seeds)
                ayni_g = (z["m1"] == tr[k]["m1"]).all(axis=(1, 2)) & (z["p"] == tr[k]["p"]).all(axis=(1, 2))
                es_m = np.abs(g.cost.values - r.cost.values) < 1e-6
                a = z["acts"]
                m = {"yontem": p, "egitim_tohumu": int(s), "kural": k, "ort_maliyet": float(g.cost.mean()),
                     "ayni_yorunge": bool(ayni_g.all()), "ayni_yorunge_gerceklesme": int(ayni_g.sum()),
                     "ayni_maliyet_gerceklesme": int(es_m.sum()),
                     "ayni_ikame_birimi_gerceklesme": int((g.sub_units.values == r.sub_units.values).sum()),
                     "ort_ikame_birimi": float(g.sub_units.mean()),
                     "karar_gunlerinde_ikame_eylemi": int((a[:, ilk:son + 1, :] == IKAME).sum()),
                     "karar_gunlerinden_once_ikame_eylemi": int((a[:, :ilk, :] == IKAME).sum())}
                out["modeller"].append(m)
                say[k]["yuzde1_yakin"] += 1; say[k]["yontem"][p]["yuzde1_yakin"] += 1
                say[k]["ayni_yorunge"] += int(m["ayni_yorunge"]); say[k]["yontem"][p]["ayni_yorunge"] += int(m["ayni_yorunge"])
                say[k]["ayni_maliyet_her_gerceklesmede"] += int(es_m.all())
    for k in KURAL:
        ay = [m for m in out["modeller"] if m["kural"] == k and m["ayni_yorunge"]]
        say[k]["ayni_yorungede_karar_gunlerinde_ikame_eylemi_toplam"] = int(sum(m["karar_gunlerinde_ikame_eylemi"] for m in ay))
        say[k]["ayni_yorungede_hic_ikame_eylemi_secmeyen_model"] = int(sum(
            m["karar_gunlerinde_ikame_eylemi"] + m["karar_gunlerinden_once_ikame_eylemi"] == 0 for m in ay))
    out["sayim"] = say
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--senaryolar", nargs="+", default=["tta28", "tta14"])
    ap.add_argument("--kesinti-gunu", type=int, default=58)
    ap.add_argument("--kesinti-suresi", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kok = pathlib.Path(a.kampanya)
    d = pd.read_parquet(kok / "summary.parquet", columns=["scenario", "policy", "kind", "train_seed", "eval_seed", "cost", "sub_units"])
    d["sub_units"] = pd.to_numeric(d["sub_units"], errors="coerce")
    out = {"uretici": "scripts/g11_uyum_ayni_yorunge.py", "yontemler": DAGITIK,
           "senaryolar": {sc: senaryo(kok, d, sc, a.kesinti_gunu, a.kesinti_suresi) for sc in a.senaryolar}}
    yol = pathlib.Path(a.out or f"data/reports/{kok.name}/uyum_ayni_yorunge.json")
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Uyum süresi senaryolarında kurallarla aynı sonucu veren eğitimler (`scripts/g11_uyum_ayni_yorunge.py`)", ""]
    for sc, r in out["senaryolar"].items():
        md += [f"## {sc} (uyum süresi {r['uyum_suresi']} gün, karar günleri {r['karar_gunleri'][0]} ile {r['karar_gunleri'][1]}, "
               f"{r['n_model']} model, {r['n_gerceklesme']} talep gerçekleşmesi)", "",
               f"Ortalama maliyet müdahalesiz politikada {r['kural_ort']['bekleme']:.1f}, koşulsuz ikamede {r['kural_ort']['kosulsuz_ikame']:.1f}. Koşulsuz "
               f"ikame ile müdahalesiz politikanın stok yörüngelerinin ilk kez ayrıldığı noktaların aralığı {r['kosulsuz_ikamenin_beklemeden_ilk_ayrildigi_nokta']}.", "",
               "| Kural | Ölçü | Toplam | " + " | ".join(AD[p] for p in DAGITIK) + " |", "|---|---|---|" + "---|" * len(DAGITIK)]
        for k, ad in (("bekleme", "Müdahalesiz politika"), ("kosulsuz_ikame", "Koşulsuz ikame")):
            s = r["sayim"][k]
            for olcu, et in (("yuzde1_yakin", "Ortalama maliyet farkı en fazla yüzde 1"), ("ayni_yorunge", "Stok yörüngesi her gün aynı")):
                md.append(f"| {ad} | {et} | {s[olcu]} | " + " | ".join(str(s["yontem"][p][olcu]) for p in DAGITIK) + " |")
        md += ["", "### Ortalama maliyet farkı en fazla yüzde 1 olan ancak stok yörüngesi farklı modeller", ""]
        for m in r["modeller"]:
            if not m["ayni_yorunge"]:
                md.append(f"- {AD[m['yontem']]}, eğitim tohumu {m['egitim_tohumu']} ({m['kural']}) için stok yörüngesi {m['ayni_yorunge_gerceklesme']}, maliyet "
                          f"{m['ayni_maliyet_gerceklesme']} gerçekleşmede aynıydı. Karar günlerinde {m['karar_gunlerinde_ikame_eylemi']} ikame eylemi seçildi.")
        b = r["sayim"]["bekleme"]
        md += ["", f"Müdahalesiz politikayla aynı stok yörüngesini izleyen {b['ayni_yorunge']} model karar günlerinde toplam "
               f"{b['ayni_yorungede_karar_gunlerinde_ikame_eylemi_toplam']} ikame eylemi seçti. Hiçbir gün ikame eylemi seçmeyen model sayısı "
               f"{b['ayni_yorungede_hic_ikame_eylemi_secmeyen_model']}.", ""]
    yol.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
