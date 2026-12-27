"""Stok paylaşımının geleceği bilen planlayıcının maliyetine etkisini ölçer.
Aynı talep gerçekleşmesinde modeli önce paylaşıma izin vererek, sonra paylaşımı engelleyerek çözer."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass


def olc(cfg, seeds, constrained: bool) -> dict:
    from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream
    from isn_ripple.baselines.dp_joint import substitute_budget
    budget = substitute_budget(cfg)   # Geleceği bilen planlayıcı da aynı dönemlik ikame kapasitesine tabidir.
    rows, t0 = [], time.time()
    for s in seeds:
        dem = demand_stream(cfg, s)
        a = build_env_oracle(cfg, demand=dem, disrupt=True, force_full=True, constrained=constrained,
                             budget=budget)
        b = build_env_oracle(cfg, demand=dem, disrupt=True, force_full=True, constrained=constrained,
                             fix_flows={"sh": {}}, budget=budget)
        rows.append((int(s), float(a["total_cost"]), float(b["total_cost"]), float(a["share_units"]),
                     a["status"], b["status"]))
    d = [r[2] - r[1] for r in rows]
    return {"kisitli": constrained, "n": len(rows),
            "paylasimli_ort": round(st.mean(r[1] for r in rows), 4),
            "paylasimsiz_ort": round(st.mean(r[2] for r in rows), 4),
            "fark_ort": round(st.mean(d), 6), "fark_max": round(max(d), 6),
            "fark_pozitif_gerceklesme": int(sum(x > 1e-6 for x in d)),
            "paylasilan_birim_ort": round(st.mean(r[3] for r in rows), 4),
            "durumlar": sorted({r[4] for r in rows} | {r[5] for r in rows}),
            "sure_s": round(time.time() - t0, 1)}


def main() -> int:
    import run_campaign as RC
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-kisitli", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    ap.add_argument("--kampanya", choices=["g8", "g9", "g10"], default="g8")
    ap.add_argument("--senaryolar", nargs="+", default=None,
                    help="g9 ve g10 için varsayılan senaryolar det emp poisson partial hard1 hard2 hard3. full senaryosunda planlayıcı her tohum için ayrı çözülmez.")
    a = ap.parse_args()
    spec = RC.load_spec(str(ROOT / "configs" / "campaign" / f"{a.kampanya}.yaml"))
    sc = {s["key"]: s for s in spec["scenarios"]}
    det, emp = RC.scenario_config(spec, sc["det"]), RC.scenario_config(spec, sc["emp"])
    out = {"det": olc(det, [0], False),
           "emp": olc(emp, list(range(a.n)), False),
           "emp_kisitli": olc(emp, list(range(a.n_kisitli)), True)}
    ek = f"_{a.kampanya}"
    if a.kampanya in ("g9", "g10"):
        for k in (a.senaryolar or ["poisson", "partial", "hard1", "hard2", "hard3"]):
            if k not in out:
                out[k] = olc(RC.scenario_config(spec, sc[k]), list(range(a.n)), False)
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"paylasim_degeri{ek}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Geleceği bilen planlayıcı için paylaşımın değeri", "",
          "| Senaryo | Talep gerçekleşmesi sayısı | Paylaşımlı | Paylaşımsız | Fark (ort / en büyük) | Fark > 0 | Paylaşılan birim (ort) |",
          "|---|---|---|---|---|---|---|"]
    for k, r in out.items():
        md.append(f"| {k} | {r['n']} | {r['paylasimli_ort']:.2f} | {r['paylasimsiz_ort']:.2f} | "
                  f"{r['fark_ort']:.2f} / {r['fark_max']:.2f} | {r['fark_pozitif_gerceklesme']} | "
                  f"{r['paylasilan_birim_ort']:.2f} |")
    (od / f"paylasim_degeri{ek}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
