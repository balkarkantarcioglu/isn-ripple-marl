"""Sabit talepte paylaşım öncelikli kural ile koşulsuz ikamenin stoklarını, teslimatlarını ve maliyetlerini karşılaştırır."""

from __future__ import annotations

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


def _ozet(iz) -> dict:
    tr = iz.transfers
    return {"maliyet": round(float(iz.total_cost), 1), "df": int(iz.demand_fulfillment),
            "istek_sayisi": len(tr), "istenen_birim": int(sum(e["requested"] for e in tr)),
            "paylasim_birimi": int(sum(e["share_qty"] for e in tr)),
            "ikame_birimi": int(sum(e["substitute_qty"] for e in tr)),
            "varis_gunleri": sorted({int(e["day"]) for e in tr})}


def hesapla() -> dict:
    import izleme_ortak as T
    rep = {"kaynak": "configs/campaign/g10.yaml det, tohum 0, record_trace", "uyum_suresi": {}}
    for tta in (0, 14, 28):
        b1, b2 = T.izle("b1_kural", tta=tta), T.izle("b2_ikame", tta=tta)
        r = {"B1_kural": _ozet(b1), "B2_kosulsuz_ikame": _ozet(b2)}
        r["ayni_yorunge"] = bool(np.array_equal(np.asarray(b1.m1), np.asarray(b2.m1))
                                 and np.array_equal(np.asarray(b1.p), np.asarray(b2.p)))
        rep["uyum_suresi"][str(tta)] = r
    return rep


def main() -> int:
    rep = hesapla()
    r0 = rep["uyum_suresi"]["0"]
    assert r0["ayni_yorunge"] and r0["B1_kural"]["maliyet"] == r0["B2_kosulsuz_ikame"]["maliyet"] == 2364.0
    assert all(v["B1_kural"]["paylasim_birimi"] == 0 for v in rep["uyum_suresi"].values())
    out = ROOT / "data" / "reports"
    (out / "paylasim_payi_det_g10.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Deterministik senaryoda paylaşımın payı (g10)", "",
          "| Uyum süresi | Politika | Maliyet | Zamanında karşılanan sipariş (DF) | İstek sayısı | İstenen birim | Paylaşılan birim | İkame birimi | Aynı yörünge |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tta, r in rep["uyum_suresi"].items():
        for pol in ("B1_kural", "B2_kosulsuz_ikame"):
            v = r[pol]
            md.append(f"| {tta} | {pol} | {v['maliyet']:.1f} | {v['df']} | {v['istek_sayisi']} | {v['istenen_birim']} | "
                      f"{v['paylasim_birimi']} | {v['ikame_birimi']} | {'evet' if r['ayni_yorunge'] else 'hayır'} |")
    (out / "paylasim_payi_det_g10.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
