"""Kesintinin ilk gününde ikame kararı verebilmenin serbest DP maliyetine etkisini ölçer.
Tedarikin müşteri siparişinden önce ve sonra stoka girdiği iki durumu ayrı ayrı inceler."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import run_campaign as RC
    from isn_ripple.baselines.dp_central import solve_dp_central
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g9.yaml"))
    ap.add_argument("--scenarios", nargs="*", default=["det", "emp"])
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    a = ap.parse_args()
    spec = RC.load_spec(a.spec)
    res = {"spec": str(pathlib.Path(a.spec).resolve().relative_to(ROOT)).replace("\\", "/"), "senaryolar": {}}
    for key in a.scenarios:
        sc = next(s for s in spec["scenarios"] if s["key"] == key)
        cfg = RC.scenario_config(spec, sc)
        r0 = solve_dp_central(cfg)
        r1 = solve_dp_central(cfg, window_delay=1)
        o0 = solve_dp_central(cfg, varis_siparisten_sonra=True)
        o1 = solve_dp_central(cfg, window_delay=1, varis_siparisten_sonra=True)
        ph = r0.physics
        res["senaryolar"][key] = {
            "stochasticity": sc["stochasticity"], "kesinti_baslangici": ph.d_start,
            "pencere_kesinti_gunu": [ph.d_start, ph.d_start + ph.d_dur], "pencere_ertesi": [ph.d_start + 1, ph.d_start + ph.d_dur],
            "serbest_dp_kesinti_gunu": r0.total, "serbest_dp_ertesi_gunden": r1.total,
            "fark": round(r1.total - r0.total, 4),
            "serbest_dp_ortam_sirasi": o0.total, "serbest_dp_ortam_sirasi_ertesi_gunden": o1.total,
            "fark_ortam_sirasi": round(o1.total - o0.total, 4)}
        print(key, res["senaryolar"][key])
    L = ["# Serbest DP'de kesinti günü karar vermenin maliyete etkisi", "",
         "Tablolar g9 için deterministik senaryoda maliyeti, stokastik senaryolarda beklenen maliyeti gösterir. Farkı bulmak için ilk kararı ertesi güne bırakan politikanın maliyetinden kesinti günü karar verebilen politikanın maliyeti çıkarılır. İlk tabloda tedarik siparişten önce stoka girer.", "",
         "| Senaryo | Karar aralığı | Serbest DP (kesinti günü karar verilebilir) | Serbest DP (kesinti günü kararı yok) | Fark |",
         "|---|---|---|---|---|"]
    for k, r in res["senaryolar"].items():
        L.append(f"| {k} | {r['pencere_kesinti_gunu'][0]}-{r['pencere_kesinti_gunu'][1]} | {r['serbest_dp_kesinti_gunu']:.2f} | "
                 f"{r['serbest_dp_ertesi_gunden']:.2f} | {r['fark']:.2f} |")
    L += ["", "İkinci tabloda tedarik siparişten sonra stoka girer. Karşılaştırmalarda kullanılan serbest DP "
          "de bu sırayı izler (`varis_siparisten_sonra=True`, `dp_serbest_o`).", "",
          "| Senaryo | Serbest DP (kesinti günü karar verilebilir) | Serbest DP (kesinti günü kararı yok) | Fark |",
          "|---|---|---|---|"]
    for k, r in res["senaryolar"].items():
        L.append(f"| {k} | {r['serbest_dp_ortam_sirasi']:.2f} | {r['serbest_dp_ortam_sirasi_ertesi_gunden']:.2f} | "
                 f"{r['fark_ortam_sirasi']:.2f} |")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dp_kesinti_gunu.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "dp_kesinti_gunu.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
