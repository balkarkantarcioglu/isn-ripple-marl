"""Deterministik replikasyonda firmaların günlük stoklarını ve teslimatlarını özetler."""

from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass


def kos(cfg: dict, politika: str, tta: int, kesinti: bool = True) -> dict:
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    oto = politika == "b1_kural"
    env = IsnParallelEnv(copy.deepcopy(cfg), disrupt_active=kesinti, collab_manual=not oto, tta=tta, seed=0)
    env.reset(seed=0)
    olay: list[dict] = []
    env.network.collaboration.on_transfer = olay.append
    F = env.network.factories
    ort, ika, mal, urn = (np.zeros((env.horizon, len(F))) for _ in range(4))
    for g in range(env.horizon):          # Bekleme politikasında firmalara elle eylem verilmez.
        env.t = g + 1
        env.env.run(until=env.t)
        for i, f in enumerate(F):
            ort[g, i], ika[g, i], mal[g, i], urn[g, i] = f.shareable_m1(), f.sub_inventory, f.m1_inventory, f.p_inventory
    assert np.allclose(ort + ika, mal)
    sup = env.network.supplier
    return {"ortak": ort, "ikame": ika, "malzeme": mal, "urun": urn, "olay": olay,
            "df": int(env.metrics.demand_fulfillment) if hasattr(env.metrics, "demand_fulfillment") else None}


def main() -> int:
    import izleme_ortak as T
    cfg = T.ayar("det")
    t0 = int(cfg["disrupsiyon"]["disrupt_start_day"]) if "disrupsiyon" in cfg and "disrupt_start_day" in cfg["disrupsiyon"] else 58
    res = {"kaynak": f"configs/campaign/{T.KAMPANYA}.yaml, det", "kesinti_gunleri": None, "durum": {}}
    for ad, pol, tta in (("bekleme", "b0_noop", 0), ("kural_tta0", "b1_kural", 0),
                         ("kural_tta14", "b1_kural", 14), ("kural_tta28", "b1_kural", 28)):
        r = kos(cfg, pol, tta)
        iz = T.izle(pol, tta=tta)
        assert np.allclose(iz.m1, r["malzeme"]) and np.allclose(iz.p, r["urun"]), ad
        d0, d1 = int(iz.disrupt_start), int(iz.disrupt_end)
        res["kesinti_gunleri"] = [d0, d1]
        k = slice(d0, d1)                           # İlk satır birinci günün sonundaki stokları gösterir.
        res["durum"][ad] = {
            "karsilanan": int(iz.demand_fulfillment),
            "kesintide_malzeme_min": r["malzeme"][k].min(0).tolist(),
            "kesintide_malzeme_max": r["malzeme"][k].max(0).tolist(),
            "kesintide_ortak_min": r["ortak"][k].min(0).tolist(),
            "kesintide_ikame_max": r["ikame"][k].max(0).tolist(),
            "kesintide_urun_min": r["urun"][k].min(0).tolist(),
            "ufukta_malzeme_max": float(r["malzeme"].max()), "ufukta_urun_max": float(r["urun"].max()),
            "F1_malzeme": "".join(str(int(x)) for x in r["malzeme"][:, 0]),
            "F1_ortak": "".join(str(int(x)) for x in r["ortak"][:, 0]),
            "F1_ikame": "".join(str(int(x)) for x in r["ikame"][:, 0]),
            "F1_urun": "".join(str(int(x)) for x in r["urun"][:, 0]),
            "varislar": [{"gun": float(e["day"]), "firma": int(e["to"]) + 1, "istenen": e["requested"],
                          "paylasim": e["share_qty"], "ikame": e["substitute_qty"]} for e in r["olay"]],
        }
        v = res["durum"][ad]["varislar"]
        gunler = sorted({x["gun"] for x in v})
        res["durum"][ad]["ayni_gun_sira"] = all([x["firma"] for x in v if x["gun"] == g] ==
                                                sorted(x["firma"] for x in v if x["gun"] == g) for g in gunler)
        res["durum"][ad]["toplam_paylasim"] = float(sum(x["paylasim"] for x in v))
    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "replikasyon_stok_ozeti.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# Tekrarlanan deneyde stokların seyri ({res['kaynak']}, kesinti günleri {res['kesinti_gunleri']})", "",
         "Stok değerleri F1, F2 ve F3 sırasıyla verilmiştir. Malzeme stoku ortak malzeme ile ikame malzemenin toplamıdır. "
         "Kesinti günlerine ve planlama döneminin tamamına ait değerler ayrı gösterilmiştir.", ""]
    for ad, d in res["durum"].items():
        L += [f"## {ad}", f"- Karşılanan sipariş sayısı: {d['karsilanan']}",
              f"- Kesintide en düşük malzeme stoku {d['kesintide_malzeme_min']}, en yüksek malzeme stoku {d['kesintide_malzeme_max']}, "
              f"en düşük ortak malzeme stoku {d['kesintide_ortak_min']}, en yüksek ikame stoku {d['kesintide_ikame_max']}",
              f"- Kesintide en düşük ürün stoku {d['kesintide_urun_min']}, planlama döneminde en yüksek malzeme stoku {d['ufukta_malzeme_max']}, "
              f"en yüksek ürün stoku {d['ufukta_urun_max']}",
              f"- İş birliği kapsamında teslimat sayısı {len(d['varislar'])}, toplam paylaşım {d['toplam_paylasim']}, "
              f"aynı gün varışlar F1, F2, F3 sırasıyla işlendi: {d['ayni_gun_sira']}",
              f"- F1 malzeme {d['F1_malzeme']}", f"- F1 ortak   {d['F1_ortak']}", f"- F1 ikame   {d['F1_ikame']}",
              f"- F1 ürün    {d['F1_urun']}", ""]
    (out / "replikasyon_stok_ozeti.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
