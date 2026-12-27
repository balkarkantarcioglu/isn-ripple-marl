"""Maliyet katsayılarının politika seçimine etkisini inceler.
Ana senaryoda kayıp satış cezasını, yaşayabilirlik ağırlığını, ikame primini ve stok tutma maliyetini değiştirir."""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(os.environ.get("ISN_REPO") or pathlib.Path(__file__).resolve().parents[1])
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
sys.stdout.reconfigure(encoding="utf-8")

TEMEL = {"p": 5.0, "lam": 8.0, "g": 1.2, "h": 1.0}
HUCRELER: list[tuple[str, dict]] = []
for _p in (5.0, 20.0, 50.0):
    for _l in (0.0, 2.0, 4.0, 8.0):
        HUCRELER.append((f"p{_p:g}_lam{_l:g}", {**TEMEL, "p": _p, "lam": _l}))
for _g in (3.0, 5.0):
    HUCRELER.append((f"g{_g:g}", {**TEMEL, "g": _g}))
for _h in (0.5, 2.0):
    HUCRELER.append((f"h{_h:g}", {**TEMEL, "h": _h}))
# Bu ek değerler koşulsuz ikamenin hangi noktada en düşük maliyeti verdiğini araştırmak için kullanılır.
UC = [("h0.25", {**TEMEL, "h": 0.25}), ("h0.1", {**TEMEL, "h": 0.1}), ("p200_lam8", {**TEMEL, "p": 200.0}),
      ("p50_lam8_h0.25", {**TEMEL, "p": 50.0, "h": 0.25})]


def _cfg(spec, par: dict) -> dict:
    import run_campaign as RC
    cfg = copy.deepcopy(RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == "emp")))
    cfg["maliyet"]["cost_lost_sale_per_unit"] = par["p"]
    cfg["maliyet"]["cost_substitute_premium"] = par["g"]
    cfg["maliyet"]["cost_holding_per_unit_day"] = par["h"]
    cfg["odul"]["viability_weight"] = par["lam"]
    return cfg


def bolum(cfg: dict, fn, seed: int, *, disrupt: bool = True) -> dict:
    """Bir bölümün maliyetini, stoklarını, kayıplarını ve ikame miktarını ölçer."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, info_sharing="local", seed=seed, collab_manual=True, disrupt_active=disrupt)
    obs, _ = env.reset(seed=seed)
    facs = env.network.factories
    cost, stok, ac, done = 0.0, 0.0, 0.0, False
    while not done:
        a = fn(obs, env)
        obs, rew, terms, _tr, _info = env.step(a)
        cost += -float(next(iter(rew.values())))
        stok += sum(f.m1_inventory + f.p_inventory for f in facs) * env.step_days
        ac += sum(1 for f in facs if f.m1_inventory == 0 and f.p_inventory == 0) * env.step_days
        done = (not env.agents) or all(terms.values())
    kayip = float(env.metrics.lost_penalty_count)
    ikame = float(env.network.collaboration.substitute_units)
    return {"cost": cost, "stok_gun": stok, "stoksuz_firma_gun": ac, "kayip": kayip, "ikame": ikame,
            "istek": float(env.network.collaboration.substitute_events),
            "df": float(env.metrics.summary()["demand_fulfillment"])}


def _ozet(rows: list[dict], par: dict) -> dict:
    o = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    c = np.array([r["cost"] for r in rows])
    o["se"] = float(c.std(ddof=1) / np.sqrt(len(c))) if len(c) > 1 else 0.0
    o["bilesen"] = {"stok_tutma": par["h"] * o["stok_gun"], "kayip_satis": par["p"] * o["kayip"],
                    "ikame_primi": par["g"] * o["ikame"], "yasayabilirlik": par["lam"] * o["stoksuz_firma_gun"]}
    o["maliyetler"] = [float(x) for x in c]
    return o


def dp_rl_istek_izi(res, cfg, seeds) -> dict:
    """Kısıtlı DP politikasının ikame istediği günleri, stok düzeylerini ve istek miktarlarını özetler."""
    from isn_ripple.baselines.b3_oracle_env import demand_stream
    from isn_ripple.baselines.dp_rl_space import SUBSTITUTE, WAIT, _apply_action, _day_events
    spec, ph = res.spec, res.spec.ph
    order = set(ph.order_days)
    stoklar, gunler, miktar, ilk = [], [], [], []
    for s in seeds:
        dem = demand_stream(cfg, s)
        for i in range(ph.n_firms):
            m1, p, sup, col = ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)
            ilk_gun = None
            for t in range(ph.T):
                a = res.policy.get((t, m1, p, sup, col), WAIT)
                ext = _apply_action(spec, t, m1, col, a)
                if a == SUBSTITUTE and ext[ph.lt_ff] > 0:
                    stoklar.append(m1 + p)
                    gunler.append(t)
                    miktar.append(ext[ph.lt_ff])
                    if ilk_gun is None:
                        ilk_gun = t
                q = int(dem.get((i, t), 0)) if t in order else 0
                m1, p, sup, col, _, _ = _day_events(spec, t, m1, p, sup, ext, q)
            ilk.append(ilk_gun)
    n_bolum = len(seeds)
    dag = {str(k): float(np.mean(np.array(stoklar) == k)) for k in sorted(set(stoklar))} if stoklar else {}
    ilkler = [x for x in ilk if x is not None]
    return {"istek_bolum_basina": len(stoklar) / n_bolum,
            "istek_miktari_ort": float(np.mean(miktar)) if miktar else 0.0,
            "istek_ani_stok_ort": float(np.mean(stoklar)) if stoklar else None,
            "istek_ani_stok_dagilimi": dag,
            "ilk_istek_gunu_ort": float(np.mean(ilkler)) if ilkler else None,
            "hic_istemeyen_firma_orani": float(np.mean([x is None for x in ilk]))}


def _is(arg):
    ad, par, hizli, spec_yolu = arg
    import run_campaign as RC
    from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
    from isn_ripple.eval.crn_runner import greedy_substitute_policy, noop_policy
    spec = RC.load_spec(spec_yolu)
    cfg = _cfg(spec, par)
    seeds = list(spec["eval_seeds"])[: (30 if hizli else None)]
    tun = list(spec["tuning_seeds"])[: (20 if hizli else None)]
    out: dict = {"par": par}
    k, tablo = RC._tune_esik(cfg, "ikame", tun)
    b0_ayar = float(np.mean([bolum(cfg, noop_policy, s)["cost"] for s in tun]))
    out["ayar"] = {"k": str(k), "tablo": tablo, "B0": b0_ayar}
    if b0_ayar <= tablo[str(k)]:
        bolge = "bekle"
    elif str(k) in ("6", "7", "8", "hep"):
        bolge = "hemen ikame"
    else:
        bolge = f"ertelemeli ikame (k={k})"
    out["bolge"] = bolge
    out["B0"] = _ozet([bolum(cfg, noop_policy, s) for s in seeds], par)
    out["B2"] = _ozet([bolum(cfg, greedy_substitute_policy, s) for s in seeds], par)
    out["B5"] = _ozet([bolum(cfg, RC._esik_policy("ikame", k), s) for s in seeds], par)
    out["B5"]["k"] = str(k)
    out["kesintisiz"] = _ozet([bolum(cfg, noop_policy, s, disrupt=False) for s in seeds], par)
    res = solve_dp_rl_space(cfg)
    es = [drive_env(res, cfg, seed=s) for s in seeds]
    c = np.array([e["total_cost"] for e in es])
    out["dp_rl"] = {"cost": float(c.mean()), "se": float(c.std(ddof=1) / np.sqrt(len(c))),
                    "beklenen": float(res.total), "ikame": float(np.mean([e["substitute_units"] for e in es])),
                    "kayip": float(np.mean([e["lost_orders"] for e in es])),
                    "df": float(np.mean([e["df"] for e in es])),
                    "uyumsuzluk": int(sum(len(e["state_mismatches"]) for e in es)),
                    "maliyetler": [float(x) for x in c], **dp_rl_istek_izi(res, cfg, seeds)}
    return ad, out


def _s(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g10.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    a = ap.parse_args()
    isler = [(ad, par, a.hizli, a.spec) for ad, par in HUCRELER + UC]
    with mp.get_context("spawn").Pool(a.isci) as havuz:
        R = dict(havuz.map(_is, isler, chunksize=1))
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    ad = "maliyet_izgarasi" + ("_hizli" if a.hizli else "")
    (od / f"{ad}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    def satir(etiket, r):
        d = r["dp_rl"]
        en = min(("B0", "B2", "B5"), key=lambda q: r[q]["cost"])
        return (f"| {etiket} | {_s(r['B0']['cost'])} | {_s(r['B2']['cost'])} | {_s(r['B5']['cost'])} | {r['B5']['k']} | "
                f"{_s(d['cost'])} | {_s(d['beklenen'])} | {_s(d['ikame'])} | {_s(r['B2']['ikame'])} | "
                f"{_s(d['istek_ani_stok_ort'], 2)} | {_s(r['kesintisiz']['cost'])} | {r['bolge']} | {en} |")

    bas = ("| Hücre | Müdahalesiz politika (B0) | Koşulsuz ikame (B2) | Ertelemeli ikame (B5) | k | Kısıtlı DP | Kısıtlı DP için beklenen maliyet | Kısıtlı DP ikame birimi | "
           "B2 ikame birimi | Kısıtlı DP istek anındaki stok | Kesinti yok | Bölge (ayar) | Değerlendirmede en düşük maliyetli kural |")
    L = ["# Maliyet katsayıları ızgarası (eğitim gerektirmeyen politikalar, ana senaryo emp, g10)", "",
         "Raporu oluşturan program `maliyet_izgarasi.py`. Tablo 0-299 numaralı talep gerçekleşmeleri için hesaplanan ortalama maliyetleri gösterir. Eşik k ve "
         "bölge, ayar için ayrılan talep gerçekleşmelerinden belirlenir. İkame miktarı, üç firmanın bölüm başına toplamıdır.", "",
         "## p × λ ızgarası (g = 1,2; h = 1)", "", bas, "|" + "---|" * 13]
    for ad_, par in HUCRELER[:12]:
        L.append(satir(f"p={par['p']:g}, λ={par['lam']:g}", R[ad_]))
    L += ["", "## İkame primi g (p = 5, λ = 8, h = 1)", "", bas, "|" + "---|" * 13,
          satir("g=1,2 (temel)", R["p5_lam8"]), satir("g=3", R["g3"]), satir("g=5", R["g5"]),
          "", "## Stok taşıma h (p = 5, λ = 8, g = 1,2)", "", bas, "|" + "---|" * 13,
          satir("h=0,5", R["h0.5"]), satir("h=1 (temel)", R["p5_lam8"]), satir("h=2", R["h2"]), "",
          "## Hemen ikame bölgesinin sınırını belirlemek için ızgara dışında incelenen değerler", "", bas, "|" + "---|" * 13,
          *[satir(", ".join(f"{k}={v:g}" for k, v in par.items()), R[ad_]) for ad_, par in UC], "",
          "## Bölge haritası (ayar için kullanılan talep gerçekleşmeleri)", "", "| p \\ λ | 0 | 2 | 4 | 8 |", "|---|---|---|---|---|"]
    for p in (5, 20, 50):
        L.append(f"| {p} | " + " | ".join(R[f"p{p}_lam{l}"]["bolge"] for l in (0, 2, 4, 8)) + " |")
    L += ["", "## Temel noktada bileşenler (p = 5, λ = 8, g = 1,2, h = 1)", "",
          "| Politika | Toplam | Stok taşıma | Kayıp satış | İkame primi | Yaşayabilirlik cezası | Kayıp sipariş | Stok-gün |",
          "|---|---|---|---|---|---|---|---|"]
    t = R["p5_lam8"]
    for etiket, q in (("Kesinti yok, müdahalesiz politika", "kesintisiz"), ("Müdahalesiz politika (B0)", "B0"), ("Koşulsuz ikame (B2)", "B2"),
                      ("Ertelemeli ikame (B5)", "B5")):
        b = t[q]["bilesen"]
        L.append(f"| {etiket} | {_s(t[q]['cost'])} | {_s(b['stok_tutma'])} | {_s(b['kayip_satis'])} | "
                 f"{_s(b['ikame_primi'])} | {_s(b['yasayabilirlik'])} | {_s(t[q]['kayip'])} | {_s(t[q]['stok_gun'])} |")
    L.append("")
    (od / f"{ad}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
