"""Geleceği bilen planlayıcının maliyetini simülasyondaki maliyet tanımıyla hesaplar.
Stokastik senaryolarda her talep gerçekleşmesi için modeli çözer ve aynı talepteki diğer politikalarla karşılaştırır."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

import yaml  # noqa: E402

from isn_ripple.baselines.b3_oracle_env import (  # noqa: E402
    SCENARIOS,
    demand_stream,
    solve_env_scenarios,
)
from isn_ripple.simulation.env import _normalize_keys, decision_settings  # noqa: E402
from isn_ripple.topology.network import fulfillment_mode  # noqa: E402

OUT_DIR = ROOT / "data" / "reports"

PINS_DAILY = {"bozulmasiz_serbest": 612.0, "bozulmali_serbest_min": 689.4,
              "bozulmali_serbest_tamservis": 689.4, "bozulmali_kisitli_tamservis": 689.4}

POLICIES = {
    "B0_bozulmasiz": (0, True, False),
    "B0_noop": (0, True, True),
    "B1_kural": (0, False, True),
    "B2_greedy_substitute": (3, True, True),
}


def rollout(cfg, aksiyon, seed, *, manual, disrupt):
    """Sabit eylemin maliyetini, karşılanan talebi ve birim bazında karşılama oranını hesaplar."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, seed=seed, collab_manual=manual, disrupt_active=disrupt)
    env.reset(seed=seed)
    toplam, bitti = 0.0, False
    while not bitti:
        _, odul, term, _, _ = env.step({a: aksiyon for a in env.agents})
        toplam += float(next(iter(odul.values())))
        bitti = (not env.agents) or all(term.values())
    s = env.metrics.summary()
    return {"cost": round(-toplam, 1), "df": int(s["demand_fulfillment"]),
            "fill": float(s["unit_fill_rate"])}


def _mean_sd(xs):
    xs = list(xs)
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Geleceği bilen planlayıcının maliyetini ortamla aynı yöntemle hesaplar.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "baseline_daily.yaml"))
    ap.add_argument("--stochasticity", default=None,
                    choices=[None, "deterministic", "demand_only", "empirical"],
                    help="Yapılandırma dosyasındaki talep senaryosunu değiştirir (full desteklenmez).")
    ap.add_argument("--n", type=int, default=30, help="stokastik senaryoda tohum sayısı (0..n-1)")
    ap.add_argument("--check", action="store_true",
                    help="Günlük deterministik sonuçları kayıtlı değerlerle karşılaştırır. Sapma varsa 1 koduyla çıkar.")
    ap.add_argument("--lambda-grid", action="store_true",
                    help="deterministik senaryoda planlayıcının λ değerine duyarlılığını da göster (0..10)")
    args = ap.parse_args()

    cfg_path = pathlib.Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.stochasticity:
        cfg["stochasticity"] = args.stochasticity
    cfg_n = _normalize_keys(cfg)
    scen = cfg_n.get("stochasticity", "deterministic")
    rule = fulfillment_mode(cfg_n)
    step = decision_settings(cfg_n)["step_days"]
    hat = "daily" if step == 1 else f"step{step}"
    tag = f"{hat}_{scen}" + ("_partial" if rule == "partial" else "")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(f"Geleceği bilen planlayıcı, ortamın maliyet hesabı, config={cfg_path.name}, hat={hat}, "
          f"senaryo={scen}, kural={rule}, λ={cfg_n.get('odul', {}).get('viability_weight')}")
    print("=" * 84)

    if scen == "deterministic":
        results = solve_env_scenarios(cfg_n)
        pol = {name: rollout(cfg_n, a, 0, manual=m, disrupt=d) for name, (a, m, d) in POLICIES.items()}
        ok = True
        for r in results:
            pin = PINS_DAILY.get(r["key"]) if (hat == "daily" and rule == "all_or_nothing") else None
            mark = ""
            if pin is not None:
                hit = abs(r["total_cost"] - pin) <= 0.1
                ok &= hit
                mark = "  [kayıtlı değerle uyumlu]" if hit else f"  [kayıtlı değerden sapma, beklenen {pin}]"
            print(f"{r['label']:32s} | {r['status']:8s} | maliyet={r['total_cost']:7.1f} "
                  f"(stok taşıma={r['holding_cost']:.0f} kayıp satış={r['lost_cost']:.0f} ikame primi={r['sub_cost']:.1f} "
                  f"λ={r['viability_cost']:.0f}) | DF={r['df']}/{r['df_eligible']}{mark}")
        print("-" * 84)
        for name, v in pol.items():
            print(f"{name:32s} | ortam    | maliyet={v['cost']:7.1f} | DF={v['df']}")
        b3 = next(r for r in results if r["key"] == "bozulmali_serbest_tamservis")["total_cost"]
        print("-" * 84)
        print("Maliyet farkı (politika − tam hizmet sağlayan serbest planlayıcı): " + ", ".join(
            f"{k}={v['cost'] - b3:.1f}" for k, v in pol.items() if k != "B0_bozulmasiz"))
        payload = {"config": cfg_path.name, "hat": hat, "step_days": step, "scenario": scen,
                   "rule": rule, "oracle": results, "policies_env": pol}
        if args.lambda_grid:
            from isn_ripple.baselines.b3_oracle_env import build_env_oracle
            grid = []
            for lam in range(0, 11):
                r0 = build_env_oracle(cfg_n, disrupt=False, viability_weight=float(lam))
                r1 = build_env_oracle(cfg_n, disrupt=True, viability_weight=float(lam))
                grid.append({"lambda": lam, "bozulmasiz": r0["total_cost"],
                             "bozulmali_serbest_min": r1["total_cost"],
                             "starved_firm_days": r1["starved_firm_days"]})
            payload["lambda_grid"] = grid
            print("Farklı λ değerlerinde planlayıcının maliyeti: " + ", ".join(
                f"λ={g['lambda']}:{g['bozulmasiz']:.0f}/{g['bozulmali_serbest_min']:.1f}" for g in grid))
        md = [f"# Geleceği bilen planlayıcının ortamdaki maliyeti ({tag})", "",
              f"Rapor komutu: `experiments/run_oracle_env.py --config {cfg_path.name}`. Model: "
              "`src/isn_ripple/baselines/b3_oracle_env.py`. Kayıtlı değerlerin testi: `tests/test_oracle_env.py`.",
              "Planlayıcı ve ortam aynı maliyet kalemlerini aynı anda hesaba katar. "
              "Aynı yörüngeyle yapılan test bunu doğrular. Aynı karar aralığındaki politikalar doğrudan karşılaştırılabilir.", "",
              "| Senaryo | Durum | Toplam | Stok taşıma | Kayıp satış | İkame primi | Yaşayabilirlik cezası | DF | İkame birimi |",
              "|---|---|--:|--:|--:|--:|--:|--:|--:|"]
        for r in results:
            md.append(f"| {r['label']} | {r['status']} | **{r['total_cost']}** | {r['holding_cost']} | "
                      f"{r['lost_cost']} | {r['sub_cost']} | {r['viability_cost']} | "
                      f"{r['df']}/{r['df_eligible']} | {r['substitute_units']:.0f} |")
        md += ["", "| Ortamdaki politika | Maliyet | DF | Tam hizmet sağlayan serbest planlayıcıya göre maliyet farkı |",
               "|---|--:|--:|--:|"]
        for k, v in pol.items():
            gap = "" if k == "B0_bozulmasiz" else f"{v['cost'] - b3:.1f}"
            md.append(f"| {k} | {v['cost']} | {v['df']} | {gap} |")
        if args.lambda_grid:
            md += ["", "λ > 1 olduğunda planlayıcı stokta 1 birim bırakarak stoksuz kalmayı önler.", "",
                   "| λ | Kesinti yok | Kesinti var, serbest planlayıcının en düşük maliyeti | Stoksuz firma-gün sayısı |", "|--:|--:|--:|--:|"]
            md += [f"| {g['lambda']} | {g['bozulmasiz']} | {g['bozulmali_serbest_min']} | "
                   f"{g['starved_firm_days']:.0f} |" for g in payload["lambda_grid"]]
        (OUT_DIR / f"oracle_env_{tag}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT_DIR / f"oracle_env_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"Rapor yazıldı: {OUT_DIR / f'oracle_env_{tag}.md'} ve .json")
        if args.check and not ok:
            print("Planlayıcının sonuçları tests/test_oracle_env.py dosyasındaki kayıtlı değerlerden farklı.")
            return 1
        return 0

    seeds = list(range(args.n))
    rows = []
    for seed in seeds:
        dem = demand_stream(cfg_n, seed)
        res = {r["key"]: r for r in solve_env_scenarios(cfg_n, seed=seed, demand=dem)}
        pol = {name: rollout(cfg_n, a, seed, manual=m, disrupt=d) for name, (a, m, d) in POLICIES.items()}
        row = {"seed": seed, "units_demanded": int(sum(dem.values()))}
        for key, r in res.items():
            row[f"oracle_{key}_cost"] = r["total_cost"]
            row[f"oracle_{key}_df"] = r["df"]
            row[f"oracle_{key}_fill"] = r["unit_fill_rate"]
            row[f"oracle_{key}_status"] = r["status"]
        for name, v in pol.items():
            row[f"{name}_cost"] = v["cost"]
            row[f"{name}_df"] = v["df"]
            row[f"{name}_fill"] = round(v["fill"], 4)
        rows.append(row)
        b3 = row["oracle_bozulmali_serbest_tamservis_cost"]
        print(f"tohum {seed:3d} | planlayıcı, kesinti yok={row['oracle_bozulmasiz_serbest_cost']:7.1f} "
              f"serbest en düşük maliyet={row['oracle_bozulmali_serbest_min_cost']:7.1f} "
              f"tam hizmet={b3:7.1f} kısıtlı={row['oracle_bozulmali_kisitli_tamservis_cost']:7.1f} | "
              f"müdahalesiz politika={row['B0_noop_cost']:7.1f} paylaşım öncelikli kural={row['B1_kural_cost']:7.1f} koşulsuz ikame={row['B2_greedy_substitute_cost']:7.1f}")

    assert all(row[f"oracle_{k}_status"] == "Optimal" for row in rows for k, _, _ in SCENARIOS)

    keys = [k for k, _, _ in SCENARIOS]
    summary = {}
    for k in keys:
        summary[f"oracle_{k}"] = {"cost": _mean_sd(r[f"oracle_{k}_cost"] for r in rows),
                                  "df": _mean_sd(r[f"oracle_{k}_df"] for r in rows),
                                  "fill": _mean_sd(r[f"oracle_{k}_fill"] for r in rows)}
    for name in POLICIES:
        summary[name] = {"cost": _mean_sd(r[f"{name}_cost"] for r in rows),
                         "df": _mean_sd(r[f"{name}_df"] for r in rows),
                         "fill": _mean_sd(r[f"{name}_fill"] for r in rows)}
    gaps = {name: _mean_sd(r[f"{name}_cost"] - r["oracle_bozulmali_serbest_tamservis_cost"] for r in rows)
            for name in POLICIES if name != "B0_bozulmasiz"}
    # Kesintinin etkisini ayırmak için her iki politikanın kesintisiz sonuçları kullanılır.
    ripple_oracle = _mean_sd(r["oracle_bozulmasiz_serbest_df"] - r["oracle_bozulmali_serbest_min_df"] for r in rows)

    print("-" * 84)
    print(f"{'':34s} {'maliyet (ort ± ss)':>22s} {'DF (ort ± ss)':>16s} {'fill':>14s}")
    for k, v in summary.items():
        print(f"{k:34s} {v['cost'][0]:10.1f} ± {v['cost'][1]:7.1f} {v['df'][0]:8.1f} ± {v['df'][1]:4.1f} "
              f"{v['fill'][0]:7.3f} ± {v['fill'][1]:5.3f}")
    print("Eşli maliyet farkı (politika − tam hizmet sağlayan serbest planlayıcı), ort ± ss: " + ", ".join(
        f"{k}={m:.1f}±{s:.1f}" for k, (m, s) in gaps.items()))

    payload = {"config": cfg_path.name, "hat": hat, "step_days": step, "scenario": scen, "rule": rule,
               "n_seeds": len(seeds), "summary": summary, "paired_gap": gaps,
               "ripple_df_oracle_ref": ripple_oracle, "rows": rows}
    (OUT_DIR / f"oracle_env_{tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(OUT_DIR / f"oracle_env_{tag}.parquet", index=False)
    except ImportError:  # pragma: no cover
        print("pandas veya pyarrow bulunamadığı için Parquet dosyası yazılmadı.")

    lab = {"oracle_bozulmasiz_serbest": "Geleceği bilen planlayıcı, kesinti yok (referans)",
           "oracle_bozulmali_serbest_min": "Geleceği bilen planlayıcı, serbest en düşük maliyet",
           "oracle_bozulmali_serbest_tamservis": "Geleceği bilen planlayıcı, serbest tam hizmet",
           "oracle_bozulmali_kisitli_tamservis": "Geleceği bilen planlayıcı, kısıtlı tam hizmet",
           "B0_bozulmasiz": "Müdahalesiz politika, kesinti yok", "B0_noop": "Müdahalesiz politika",
           "B1_kural": "Paylaşım öncelikli kural", "B2_greedy_substitute": "Koşulsuz ikame"}
    md = [f"# Geleceği bilen planlayıcının her tohum için ortamdaki maliyeti ({tag})", "",
          f"Rapor komutu: `experiments/run_oracle_env.py --config {cfg_path.name} --stochasticity {scen} "
          f"--n {len(seeds)}`. Her tohum için gerçekleşen sipariş akışı "
          "(`demand_stream`) ortamla aynı rastgele sayı sırasıyla üretilir ve MILP modeline verilir. "
          "Politikalar aynı tohumlarla çalıştırılır (CRN). Sonuçlar eşlidir. Maliyetler ortamla aynı yöntemle hesaplanır.", "",
          f"Kural: **{rule}**. Kayıp satış cezası " +
          ("sipariş başına" if rule == "all_or_nothing" else "birim başına") +
          " hesaplanır. İki kuralın maliyetleri ayrı tablolarda gösterilir.", "",
          "| Satır | Maliyet (ort ± ss) | DF (ort ± ss) | Karşılama oranı (ort ± ss) |", "|---|--:|--:|--:|"]
    for k, v in summary.items():
        md.append(f"| {lab[k]} | {v['cost'][0]:.1f} ± {v['cost'][1]:.1f} | {v['df'][0]:.1f} ± "
                  f"{v['df'][1]:.1f} | {v['fill'][0]:.3f} ± {v['fill'][1]:.3f} |")
    md += ["", "Eşli maliyet farkı (politika − tam hizmet sağlayan serbest planlayıcı, öngörü ve ayrıntılı karar verme olanağının değeri):", ""]
    md += [f"- {lab[k]}: **{m:.1f} ± {s:.1f}**" for k, (m, s) in gaps.items()]
    md += ["", f"Kesintinin zamanında karşılanan sipariş sayısına (DF) etkisi (planlayıcının kesintisiz sonucu − kesintide en düşük maliyetli serbest çözümün sonucu): "
           f"{ripple_oracle[0]:.1f} ± {ripple_oracle[1]:.1f} sipariş.", "",
           "Deterministik senaryoda tam hizmet ve en düşük maliyet sınırları aynıdır. Stokastik senaryoda "
           "kayıp satış maliyeti düşükse sınırlar farklılaşabilir. Günlük kararlarda kısıtlı ve serbest çözümler yalnızca pencere sınırında "
           "(58. ve 59. günler arasında) farklılaşır."]
    (OUT_DIR / f"oracle_env_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Rapor yazıldı: {OUT_DIR / f'oracle_env_{tag}.md'} (+ .json, .parquet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
