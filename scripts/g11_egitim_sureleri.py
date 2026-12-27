"""Eğitim kayıtlarındaki süreleri saniye cinsinden özetler ve DP çözümlerinde ziyaret edilen durumları sayar.
Ortak kapasite için `--ortak` seçeneğini kullanın. `--durumsuz` seçeneği durum sayımını atlar."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
OGRENEN = ["B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde", "IPPO_ctrl"]
AD = {"B4_central": "Merkezi ajan", "IPPO_local": "IPPO-yerel", "IPPO_shared": "IPPO-paylaşımlı",
      "MAPPO_ctde": "MAPPO", "IPPO_ctrl": "IPPO-denetim"}


def egitim_sureleri(kok: pathlib.Path, senaryo: str) -> dict:
    r = {}
    for p in OGRENEN:
        kayit = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((kok / "train" / senaryo).glob(f"{p}_s*.json"))]
        w = [float(k["wall_time_s"]) for k in kayit]
        if not w:
            continue
        r[p] = {"ad": AD[p], "n_model": len(w), "medyan_s": float(np.median(w)), "en_az_s": float(min(w)),
                "en_cok_s": float(max(w)), "ortam_gunu": sorted({int(k["timesteps"]) for k in kayit}),
                "torch_is_parcacigi": sorted({int(k["torch_threads"]) for k in kayit})}
    return r


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g11t.yaml"))
    ap.add_argument("--senaryo", default="emp")
    ap.add_argument("--ortak", action="store_true", help="İkame kapasitesi sınırlıyken ortak DP çözümlerindeki durumları sayar (2-3 GB bellek gerekir).")
    ap.add_argument("--hard", default="hard1")
    ap.add_argument("--durumsuz", action="store_true", help="Yalnızca eğitim sürelerini verir. DP çözümünü atlar.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import run_campaign as RC
    spec = RC.load_spec(a.spec)
    kok = pathlib.Path(spec["_out"])
    out = {"uretici": "scripts/g11_egitim_sureleri.py", "kampanya": spec["name"], "senaryo": a.senaryo,
           "egitim": egitim_sureleri(kok, a.senaryo), "durum_sayisi": {}}
    if not out["egitim"]:
        sys.exit(f"Eğitim kaydı bulunamadı ({kok / 'train' / a.senaryo}). Dosya yazılmadı.")
    if not a.durumsuz:
        from isn_ripple.baselines.dp_central import solve_dp_central
        from isn_ripple.baselines.dp_rl_space import solve_dp_rl_space
        cfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == a.senaryo))
        out["durum_sayisi"]["dp_rl"] = int(solve_dp_rl_space(cfg).n_states)
        out["durum_sayisi"]["dp_serbest"] = int(solve_dp_central(cfg, varis_siparisten_sonra=True).n_states)
        if a.ortak:
            from isn_ripple.baselines.dp_joint import solve_dp_central_joint, solve_dp_rl_joint
            hcfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == a.hard))
            out["durum_sayisi"][f"dp_rl_ortak_{a.hard}"] = int(solve_dp_rl_joint(hcfg).n_states)
            out["durum_sayisi"][f"dp_serbest_ortak_{a.hard}"] = int(solve_dp_central_joint(hcfg, varis_siparisten_sonra=True).n_states)
    yol = pathlib.Path(a.out) if a.out else ROOT / "data" / "reports" / spec["name"] / "egitim_sureleri.json"
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Eğitim süreleri ve durum sayıları ({spec['name']}, senaryo {a.senaryo}, `scripts/g11_egitim_sureleri.py`)", "",
          "Eğitim süresi, on iki iş aynı anda çalışırken geçen süredir. Tabloda `wall_time_s` alanındaki değerler saniye cinsinden verilmiştir.", "",
          "| Yöntem | Model sayısı | Medyan | En az | En çok |", "|---|---|---|---|---|"]
    for p, v in out["egitim"].items():
        md.append(f"| {v['ad']} | {v['n_model']} | {v['medyan_s']:.1f} | {v['en_az_s']:.1f} | {v['en_cok_s']:.1f} |")
    md += ["", "| Kesin çözüm | Durum sayısı |", "|---|---|"] + [f"| {k} | {v} |" for k, v in out["durum_sayisi"].items()]
    yol.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
