"""Serbest ve kısıtlı DP çözümlerini geleceği bilen planlayıcının sonuçlarıyla karşılaştırır.
Deterministik ve stokastik talep senaryolarını inceler ve problem boyutunun çözüm süresine etkisini ölçer."""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

import yaml  # noqa: E402

from isn_ripple.baselines.b3_oracle_env import build_env_oracle, demand_stream  # noqa: E402
from isn_ripple.baselines.dp_central import (  # noqa: E402
    demand_pmf,
    simulate_policy,
    solve_dp_central,
    state_space_report,
)
from isn_ripple.baselines.dp_rl_space import (  # noqa: E402
    SUBSTITUTE,
    WAIT,
    drive_env,
    solve_dp_rl_space,
)
from isn_ripple.simulation.env import _normalize_keys, decision_settings  # noqa: E402
from isn_ripple.topology.network import fulfillment_mode  # noqa: E402

OUT_DIR = ROOT / "data" / "reports"

PINS_DAILY = {"dp_serbest": 689.4, "dp_rl": 1718.4}


def rollout(cfg, aksiyon, seed, *, manual, disrupt=True):
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, seed=seed, collab_manual=manual, disrupt_active=disrupt)
    env.reset(seed=seed)
    toplam, bitti = 0.0, False
    while not bitti:
        _, odul, term, _, _ = env.step({a: aksiyon for a in env.agents})
        toplam += float(next(iter(odul.values())))
        bitti = (not env.agents) or all(term.values())
    s = env.metrics.summary()
    return {"cost": round(-toplam, 1), "df": int(s["demand_fulfillment"])}


def _ms(xs):
    xs = list(xs)
    return round(statistics.mean(xs), 1), round(statistics.stdev(xs) if len(xs) > 1 else 0.0, 1)


def deterministic_block(cfg: dict) -> dict:
    out = {}
    o_free = build_env_oracle(cfg, disrupt=True, force_full=True)
    o_nod = build_env_oracle(cfg, disrupt=False)
    out["oracle_serbest_tamservis"] = o_free["total_cost"]
    out["oracle_bozulmasiz"] = o_nod["total_cost"]
    caps = []
    for ci, co in ((8, 3), (10, 4), (14, 6)):
        r = solve_dp_central(cfg, cap_inv=ci, cap_order=co)
        caps.append({"cap_inv": ci, "cap_order": co, "total": r.total, "states": r.n_states,
                     "max_day": r.n_states_max_day, "sec": round(r.seconds, 2)})
    out["dp_serbest_caps"] = caps
    out["dp_serbest"] = caps[1]["total"]
    out["dp_serbest_free_ship"] = solve_dp_central(cfg, ship_rule="free").total
    out["dp_serbest_bozulmasiz"] = solve_dp_central(cfg, disrupt=False).total
    r = solve_dp_central(cfg)
    sim = simulate_policy(r, demand_stream(cfg, 0))
    imp = build_env_oracle(cfg, demand=demand_stream(cfg, 0), fix_flows=sim["flows"])
    out["dp_serbest_sim"] = {k: v for k, v in sim.items() if k != "flows"}
    out["dp_serbest_milp_dayatma"] = {"status": imp["status"], "total": imp["total_cost"]}
    rb = solve_dp_rl_space(cfg)
    out["dp_rl"] = rb.total
    out["dp_rl_states"] = rb.n_states
    drv = drive_env(rb, cfg)
    out["dp_rl_env"] = {"total": drv["total_cost"], "df": drv["df"], "sub": drv["substitute_units"],
                        "mismatches": len(drv["state_mismatches"])}
    out["env_B0"] = rollout(cfg, 0, 0, manual=True)
    out["env_B1"] = rollout(cfg, 0, 0, manual=False)
    out["env_B2"] = rollout(cfg, 3, 0, manual=True)
    out["env_B0_bozulmasiz"] = rollout(cfg, 0, 0, manual=True, disrupt=False)
    return out


def stochastic_block(cfg: dict, n: int) -> dict:
    out = {"n": n, "pmf": demand_pmf(cfg)}
    t0 = time.perf_counter()
    ra = solve_dp_central(cfg)
    rf = solve_dp_central(cfg, ship_rule="free")
    rb = solve_dp_rl_space(cfg)
    out["dp_serbest_expected"] = round(ra.total, 1)
    out["dp_serbest_free_ship_expected"] = round(rf.total, 1)
    out["dp_rl_expected"] = round(rb.total, 1)
    out["dp_states"] = {"serbest": ra.n_states, "rl": rb.n_states}
    rows = []
    for seed in range(n):
        d = demand_stream(cfg, seed)
        sa = simulate_policy(ra, d)
        imp = build_env_oracle(cfg, demand=d, fix_flows=sa["flows"])
        assert imp["status"] == "Optimal" and abs(imp["total_cost"] - sa["total_cost"]) < 0.05, \
            (seed, imp["status"], imp["total_cost"], sa["total_cost"])
        o_ts = build_env_oracle(cfg, demand=d, disrupt=True, force_full=True)
        o_min = build_env_oracle(cfg, demand=d, disrupt=True)
        e_rl = drive_env(rb, cfg, seed=seed)
        assert not e_rl["state_mismatches"], (seed, e_rl["state_mismatches"][:2])
        rows.append({
            "seed": seed,
            "oracle_min": o_min["total_cost"], "oracle_tamservis": o_ts["total_cost"],
            "dp_serbest": sa["total_cost"], "dp_serbest_df": sa["df"],
            "dp_rl": e_rl["total_cost"], "dp_rl_df": e_rl["df"], "dp_rl_sub": e_rl["substitute_units"],
        })
        for name, (act, man) in {"B0": (0, True), "B1": (0, False), "B2": (3, True)}.items():
            r = rollout(cfg, act, seed, manual=man)
            rows[-1][name] = r["cost"]
            rows[-1][name + "_df"] = r["df"]
    out["rows"] = rows
    keys = ["oracle_min", "oracle_tamservis", "dp_serbest", "dp_rl", "B0", "B1", "B2"]
    out["mean_sd"] = {k: _ms(r[k] for r in rows) for k in keys}
    out["paired_gap"] = {
        "dp_serbest_minus_oracle_tamservis": _ms(r["dp_serbest"] - r["oracle_tamservis"] for r in rows),
        "dp_rl_minus_dp_serbest": _ms(r["dp_rl"] - r["dp_serbest"] for r in rows),
        "B1_minus_dp_rl": _ms(r["B1"] - r["dp_rl"] for r in rows),
        "B2_minus_dp_rl": _ms(r["B2"] - r["dp_rl"] for r in rows),
    }
    out["df_mean"] = {k: round(statistics.mean(r[k + "_df"] for r in rows), 1)
                      for k in ("dp_serbest", "dp_rl", "B0", "B1", "B2")}
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def _md_det(cfg_name, line, rule, d: dict) -> str:
    L = [f"## Deterministik ({cfg_name}, hat: {line}, kural: {rule})", ""]
    L.append("| Basamak | Toplam | Not |")
    L.append("|---|--:|---|")
    L.append(f"| Geleceği bilen planlayıcı (serbest MILP), kesinti yok | {d['oracle_bozulmasiz']} | referans |")
    L.append(f"| Serbest DP, kesinti yok | {d['dp_serbest_bozulmasiz']} | = planlayıcının maliyeti |")
    L.append(f"| Geleceği bilen planlayıcı (serbest MILP), kesinti var, tam hizmet | {d['oracle_serbest_tamservis']} | geleceği bilerek ulaşılan en düşük maliyet |")
    L.append(f"| **Serbest DP (geriye doğru çözüm)** | **{d['dp_serbest']}** | MILP ile aynı maliyet. Deterministik senaryoda "
             f"geleceği bilmek maliyeti değiştirmez |")
    L.append(f"| Serbest DP, sevk miktarı da karar değişkeni (`free`) | {d['dp_serbest_free_ship']} | |")
    L.append(f"| DP yörüngesiyle sınırlandırılan MILP | {d['dp_serbest_milp_dayatma']['total']} | "
             f"{d['dp_serbest_milp_dayatma']['status']}, DF {d['dp_serbest_sim']['df']}, "
             f"ikame {d['dp_serbest_sim']['substitute_units']} birim |")
    L.append(f"| **Kısıtlı DP** ((s,S) sabit + {{wait, substitute}}) | **{d['dp_rl']}** | "
             f"Ortamda uygulandığında maliyet {d['dp_rl_env']['total']} (DF {d['dp_rl_env']['df']}, ikame "
             f"{d['dp_rl_env']['sub']}, durum uyuşmazlığı {d['dp_rl_env']['mismatches']}) |")
    L.append(f"| Paylaşım öncelikli kural (ortam) | {d['env_B1']['cost']} | DF {d['env_B1']['df']} |")
    L.append(f"| Koşulsuz ikame (ortam) | {d['env_B2']['cost']} | DF {d['env_B2']['df']} |")
    L.append(f"| Müdahalesiz politika (ortam) | {d['env_B0']['cost']} | DF {d['env_B0']['df']} |")
    L.append("")
    L.append("Serbest DP maliyetinin üst sınırlara duyarlılığı: " + ", ".join(
        f"cap_inv={c['cap_inv']}/cap_order={c['cap_order']} için maliyet {c['total']} "
        f"({c['states']} durum, {c['sec']} s)" for c in d["dp_serbest_caps"]))
    L.append("")
    pc = round(d["dp_rl"] - d["dp_serbest"], 1)
    hb1 = round(d["env_B1"]["cost"] - d["dp_rl"], 1)
    hb2 = round(d["env_B2"]["cost"] - d["dp_rl"], 1)
    L.append(f"Kararları (s,S) politikası ve mekanizma seçimiyle sınırlamanın ek maliyeti {pc}. Maliyetin "
             f"aynı eylem uzayındaki en düşük maliyetten farkı paylaşım öncelikli kuralda {hb1}, koşulsuz ikamede {hb2}. RL politikalarının farkı aynı "
             f"tohumlarda kısıtlı DP'ye göre ölçülür.")
    return "\n".join(L)


def _md_stoch(cfg_name, line, rule, scen, s: dict) -> str:
    pmf_s = {k: round(v, 4) for k, v in s["pmf"].items() if v > 1e-4}
    L = [f"## Stokastik talep ({scen}, pmf {pmf_s}; {cfg_name}, hat: {line}, kural: {rule}; "
         f"n = {s['n']} tohum, CRN)", ""]
    L.append(f"Beklenen değerler (tam DP): serbest {s['dp_serbest_expected']}, sevk miktarı da serbestken "
             f"{s['dp_serbest_free_ship_expected']}, kısıtlı DP {s['dp_rl_expected']} "
             f"(durum: {s['dp_states']}). Süre {s['seconds']} s.")
    L.append("")
    L.append("| Basamak | Ort ± SS | Not |")
    L.append("|---|--:|---|")
    ms = s["mean_sd"]
    L.append(f"| Geleceği bilen planlayıcı (MILP), en düşük maliyet (alt sınır) | {ms['oracle_min'][0]} ± {ms['oracle_min'][1]} | öngörülü |")
    L.append(f"| Geleceği bilen planlayıcı (MILP), tam hizmet | {ms['oracle_tamservis'][0]} ± {ms['oracle_tamservis'][1]} | öngörülü |")
    L.append(f"| **Serbest DP (geleceği bilmeden ulaşılan en düşük maliyet)** | **{ms['dp_serbest'][0]} ± {ms['dp_serbest'][1]}** | "
             f"Her tohumda simülasyon ile aynı yörüngeyi izleyen MILP sonuçları eşleşti. Ortalama DF {s['df_mean']['dp_serbest']} |")
    L.append(f"| **Kısıtlı DP** | **{ms['dp_rl'][0]} ± {ms['dp_rl'][1]}** | Ortamda uygulandı. "
             f"Ortalama DF {s['df_mean']['dp_rl']} |")
    L.append(f"| Paylaşım öncelikli kural | {ms['B1'][0]} ± {ms['B1'][1]} | Ortalama DF {s['df_mean']['B1']} |")
    L.append(f"| Koşulsuz ikame | {ms['B2'][0]} ± {ms['B2'][1]} | Ortalama DF {s['df_mean']['B2']} |")
    L.append(f"| Müdahalesiz politika | {ms['B0'][0]} ± {ms['B0'][1]} | Ortalama DF {s['df_mean']['B0']} |")
    L.append("")
    g = s["paired_gap"]
    L.append("Eşli maliyet farkları (ort ± SS): öngörü değeri (Serbest DP − tam hizmet sağlayan planlayıcı) "
             f"{g['dp_serbest_minus_oracle_tamservis'][0]} ± {g['dp_serbest_minus_oracle_tamservis'][1]}, "
             f"kısıtlamanın ek maliyeti (kısıtlı DP − serbest DP) {g['dp_rl_minus_dp_serbest'][0]} ± "
             f"{g['dp_rl_minus_dp_serbest'][1]}, paylaşım öncelikli kural − kısıtlı DP {g['B1_minus_dp_rl'][0]} ± {g['B1_minus_dp_rl'][1]}, "
             f"koşulsuz ikame − kısıtlı DP {g['B2_minus_dp_rl'][0]} ± {g['B2_minus_dp_rl'][1]}.")
    return "\n".join(L)


def _md_scale(rows) -> str:
    L = ["## Durum sayısının firma sayısıyla değişimi (tam DP; günlük hat, cap_inv=10, cap_order=4)", "",
         "Ayrıştırılmış (paylaşımsız) DP firma başına çözülür ve n ile doğrusal büyür. Paylaşım "
         "firmaları ortak duruma bağlar ve ortak durum sayısı (firma başına durum × yuva başına "
         "paylaşım çarpanı^lt_ff)^n ile üstel büyür. 1e8 durum/gün tek makinede pratik sınır kabul edildi.",
         "", "| lt_ff | n | firma başına durum (toplam / en yoğun gün) | süre (s) | ayrışık toplam | "
         "ortak (paylaşımlı) durum/gün | uygulanabilir? |", "|--:|--:|--:|--:|--:|--:|:--:|"]
    for r in rows:
        L.append(f"| {r['lt_ff']} | {r['n_firms']} | {r['per_firm_states_total']} / "
                 f"{r['per_firm_states_max_day']} | {r['per_firm_seconds']} | {r['decoupled_states_total']} | "
                 f"{r['coupled_joint_states_per_day']:.2e} | {'evet' if r['coupled_feasible_1e8'] else 'hayır'} |")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dinamik programlama çözümlerini karşılaştırır.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "baseline_daily.yaml"))
    ap.add_argument("--stochasticity", default="empirical", choices=["empirical", "poisson"],
                    help="stokastik talep senaryosu: empirical | poisson (demand_only+poisson)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--no-stochastic", action="store_true")
    ap.add_argument("--scale", action="store_true", help="durum sayısının firma sayısıyla nasıl değiştiğini de göster")
    ap.add_argument("--check", action="store_true",
                    help="Yalnızca deterministik senaryoyu çalıştırır. Günlük sonuçlar kayıtlı değerlerden (689,4 / 1718,4) saparsa 1 koduyla çıkar.")
    args = ap.parse_args()
    if args.check:
        args.no_stochastic = True

    cfg_path = pathlib.Path(args.config)
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = _normalize_keys(cfg_raw)
    line = "günlük" if decision_settings(cfg)["step_days"] == 1 else "üç günlük"
    rule = fulfillment_mode(cfg)
    tag = cfg_path.stem.replace("baseline_", "") if cfg_path.stem != "baseline" else "old"
    report = {"config": str(cfg_path), "line": line, "rule": rule}

    cfg_det = copy.deepcopy(cfg)
    cfg_det["stochasticity"] = "deterministic"
    report["deterministic"] = deterministic_block(cfg_det)
    md = [f"# Dinamik programlama çözümleri ({tag})", "",
          "Raporu oluşturan program `experiments/run_dp.py`. Modüller: `src/isn_ripple/baselines/dp_central.py` (serbest merkezi MDP, "
          "firma başına tam DP), `src/isn_ripple/baselines/dp_rl_space.py` (kısıtlı DP, ortamla aynı "
          "geçiş kuralları).", "",
          _md_det(cfg_path.name, line, rule, report["deterministic"])]
    scen = None
    if not args.no_stochastic:
        cfg_st = copy.deepcopy(cfg)
        if args.stochasticity == "empirical":
            cfg_st["stochasticity"] = "empirical"
            scen = "empirical"
        else:
            cfg_st["stochasticity"] = "demand_only"
            cfg_st.setdefault("stokastisite", {})["demand_quantity_dist"] = "poisson"
            scen = "poisson"
        report["stochastic"] = stochastic_block(cfg_st, args.n)
        md.append("")
        md.append(_md_stoch(cfg_path.name, line, rule, scen, report["stochastic"]))
    if args.scale:
        report["scale"] = state_space_report(cfg_det)
        md.append("")
        md.append(_md_scale(report["scale"]))

    if args.check:
        d = report["deterministic"]
        ok = (d["dp_serbest"] == PINS_DAILY["dp_serbest"] and d["dp_rl"] == PINS_DAILY["dp_rl"]
              and d["dp_rl_env"]["mismatches"] == 0 and d["dp_serbest_milp_dayatma"]["status"] == "Optimal"
              and abs(d["dp_serbest_milp_dayatma"]["total"] - PINS_DAILY["dp_serbest"]) < 0.05)
        print("DP denetimi:", "OK" if ok else "FAIL",
              f"(serbest {d['dp_serbest']} / kısıtlı DP {d['dp_rl']} / MILP doğrulaması {d['dp_serbest_milp_dayatma']})")
        if not ok:
            return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    label = f"dp_{tag}" + (f"_{scen}" if scen else "")
    (OUT_DIR / f"{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / f"{label}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nRapor: {OUT_DIR / (label + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
