"""Geleceği bilen planlayıcının tüm siparişleri karşıladığında katlandığı maliyeti raporlar.
Kayıtlı sonuçları tam karşılama şartı olmadan elde edilen en düşük maliyetle karşılaştırır."""

from __future__ import annotations
import argparse, json, pathlib
import pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--senaryo", default="emp")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kok = pathlib.Path(a.kampanya)
    d = pd.read_parquet(kok / "summary.parquet",
                        columns=["scenario", "policy", "kind", "eval_seed", "cost", "cost_tamservis", "status", "status_tamservis"])
    d = d[(d.scenario == a.senaryo) & (d.kind == "exact")]
    o = d[d.policy == "oracle"]
    ts = pd.to_numeric(o.cost_tamservis, errors="coerce")
    serbest = d[d.policy == "dp_serbest_o"].cost.mean()
    out = {"uretici": "scripts/g11t_planlayici_tamservis.py", "kampanya": kok.as_posix(), "senaryo": a.senaryo,
           "kaynak": "summary.parquet oracle satırları: cost (en düşük maliyet), cost_tamservis (force_full=True); experiments/run_campaign.py run_exact",
           "n_gerceklesme": int(len(o)), "cekilis": [int(o.eval_seed.min()), int(o.eval_seed.max())],
           "planlayici_ort": float(o.cost.mean()), "planlayici_tamservis_ort": float(ts.mean()),
           "durum": o.status.value_counts().to_dict(), "durum_tamservis": o.status_tamservis.value_counts().to_dict(),
           "tamservis_eksi_planlayici_ort": float((ts - o.cost).mean()),
           "serbest_dp_ort": float(serbest),
           "serbest_dp_eksi_tamservis": float(serbest - ts.mean())}
    yol = pathlib.Path(a.out or f"data/reports/{kok.name}/planlayici_tamservis.json")
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
