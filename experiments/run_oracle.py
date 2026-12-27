"""Geleceği bilen planlayıcının dört senaryodaki maliyet sınırlarını raporlar.
`--check` seçeneği sonuçları beklenen değerlerle karşılaştırır."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

import yaml  # noqa: E402

from isn_ripple.baselines.b3_milp_oracle import EXPECTED_BOUNDS, solve_all  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "baseline.yaml"
OUT_DIR = ROOT / "data" / "reports"


def main() -> int:
    ap = argparse.ArgumentParser(description="Geleceği bilen planlayıcının maliyet sınırlarını hesaplar (MILP/LP).")
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--check", action="store_true",
                    help="Sonuçları EXPECTED_BOUNDS içindeki kayıtlı değerlerle karşılaştırır. Sapma varsa 1 koduyla çıkar.")
    args = ap.parse_args()

    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    results = solve_all(cfg)

    print("=" * 78)
    print("Geleceği bilen planlayıcı (stok taşıma, kayıp satış ve ikame primi, yoldaki birimler dahil)")
    print("=" * 78)
    ok = True
    for r in results:
        pin = EXPECTED_BOUNDS.get(r["key"])
        mark = ""
        if pin is not None:
            hit = abs(r["total_cost"] - pin) <= 0.1
            ok &= hit
            mark = "  [kayıtlı değerle uyumlu]" if hit else f"  [kayıtlı değerden sapma, beklenen {pin}]"
        print(f"{r['label']:32s} | {r['status']:8s} | maliyet={r['total_cost']:7.1f} "
              f"(stok taşıma={r['holding_cost']:.0f}, kayıp satış={r['lost_cost']:.0f}, "
              f"ikame primi={r['sub_cost']:.1f}) | karşılanan={r['fulfilled']:.0f}/{r['demand_total']}"
              f"{mark}")
    print("-" * 78)
    print("Planlayıcı, stok maliyetini birim ve gün başına hesaplar. Bu tutar RL ortamındaki")
    print("adım maliyetleriyle doğrudan toplanamaz (müdahalesiz politika 2742).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "oracle_bounds.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# Geleceği bilen planlayıcının maliyet sınırları", "",
          "Raporu `experiments/run_oracle.py` oluşturur. Model `src/isn_ripple/baselines/b3_milp_oracle.py` dosyasındadır.",
          "`tests/test_oracle.py` sonuçları kayıtlı değerlerle karşılaştırır.",
          "",
          "| Senaryo | Durum | Toplam | Stok taşıma | Kayıp satış | İkame primi | Karşılanan |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['label']} | {r['status']} | **{r['total_cost']}** | "
                  f"{r['holding_cost']} | {r['lost_cost']} | {r['sub_cost']} | "
                  f"{r['fulfilled']:.0f}/{r['demand_total']} |")
    md += ["",
           "Planlayıcı stok maliyetini birim ve gün başına hesaplar (kesinti yokken 324).",
           "RL ortamında ise maliyet adım başına hesaplanır (müdahalesiz politika 2742).",
           "Sınır yalnızca h, p ve g katsayılarıyla hesaplanan maliyeti kapsar. Yaşayabilirlik cezası hesaba katılmaz."]
    (OUT_DIR / "oracle_bounds.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Rapor yazıldı: {OUT_DIR / 'oracle_bounds.json'} ve .md")

    if args.check and not ok:
        print("Planlayıcının sonuçları kayıtlı değerlerden farklı.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
