"""Firma sayısı arttıkça ortak kısıtlı DP için durum ızgarasının boyutunu ve tek dizinin bellek gereksinimini hesaplar.
Bir, iki ve üç firma için çözüm süresini de ölçer. `--dene4` seçeneği dört firmalı modeli de çözer."""

from __future__ import annotations

import json
import pathlib
import sys
import time

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import resource
except ImportError:  # Windows'ta bu modül yoktur, bellek ölçülmez.
    resource = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.run_campaign import load_spec, scenario_config  # noqa: E402
from isn_ripple.baselines import dp_joint as J  # noqa: E402


def cfg_for(n: int) -> dict:
    spec = load_spec(str(ROOT / "configs/campaign/g8.yaml"))
    sc = {s["key"]: s for s in spec["scenarios"]}["hard1"]
    cfg = scenario_config(spec, sc)
    cfg["topoloji"]["n_firms"] = n
    return cfg


def grid_size(cfg: dict, n: int) -> dict:
    rspec = J.rl_spec_from_cfg(cfg, disrupt=True, tta=0, viability_weight=None)
    cap = J.substitute_budget(cfg)
    tab = J._FirmTablesRl(rspec, J.demand_pmf(cfg), dcap=cap)
    sizes = [len(tab.states[t]) for t in range(rspec.ph.T + 1)]
    cells = [(int(cap) + 1) * s ** n for s in sizes]
    return {"butce": cap, "firma_basina_durum_en_yogun_gun": max(sizes),
            "ortak_izgara_en_yogun_gun": max(cells), "ortak_izgara_ufuk_toplami": sum(cells),
            "tek_dizi_bellegi_GB": round(max(cells) * 8 / 1e9, 2)}


def tepe_bellek_gb() -> float | None:
    """Programın kullandığı en yüksek belleği GB olarak döndürür. Windows'ta ölçüm yapılmaz."""
    if resource is None:
        return None
    birim = 1e9 if sys.platform == "darwin" else 1e6      # macOS bayt, Linux kilobayt verir.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / birim, 2)


def main() -> None:
    dene4 = "--dene4" in sys.argv
    rows = []
    for n in (1, 2, 3, 4, 5):
        cfg = cfg_for(n)
        row = {"n_firma": n, **grid_size(cfg, n)}
        if n <= 3 or (n == 4 and dene4):
            r = J.solve_dp_rl_joint(cfg)
            row.update({"durum": "çözüldü", "beklenen_maliyet": round(r.value, 2),
                        "sure_s": round(r.seconds, 1),
                        "tepe_bellek_GB": tepe_bellek_gb()})
        else:
            row["durum"] = "çözülmedi (yalnız ızgara boyutu)"
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out = ROOT / "data/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dp_olcek_ortak.json").write_text(json.dumps(
        {"senaryo": "hard1 (3 günde 1 birim ikame kapasitesi, ampirik talep, g8)", "satirlar": rows,
         "not_n4": "7 GB bellekte denendi, bellek yetmediği için tamamlanamadı"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# İkame kapasitesi sınırlıyken ortak kısıtlı DP'nin bellek ve süre gereksinimi (hard1, g8)", "",
          "| Firma sayısı (n) | firma başına durum (en yoğun gün) | ortak ızgara (en yoğun gün) | tek dizi (GB) | süre (s) | tepe bellek (GB) | durum |",
          "|--:|--:|--:|--:|--:|--:|---|"]
    for r in rows:
        md.append(f"| {r['n_firma']} | {r['firma_basina_durum_en_yogun_gun']} | {r['ortak_izgara_en_yogun_gun']:,} | "
                  f"{r['tek_dizi_bellegi_GB']} | {r.get('sure_s', '')} | {r.get('tepe_bellek_GB') or ''} | {r['durum']} |")
    md += ["", "Dört firmalı model 7 GB bellekle çözülememiştir."]
    (out / "dp_olcek_ortak.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
