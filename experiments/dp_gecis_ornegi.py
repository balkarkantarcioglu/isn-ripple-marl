"""Deterministik senaryoda kısıtlı DP politikasının günlük stok geçişlerini gösterir."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass

PIN = {"g9": 1718.4, "g10": 1821.6}       # Bu değerler deterministik senaryodaki toplam ağ maliyetleridir.
DOSYA = {"g9": "dp_gecis_ornegi", "g10": "dp_gecis_ornegi_g10"}


def gecis_ornegi(kampanya: str = "g10") -> dict:
    """İlk firmanın günlük geçişlerini çıkarır ve kısıtlı DP politikasını simülasyonda uygular."""
    import run_campaign as RC
    from isn_ripple.baselines import dp_rl_space as d
    spec = RC.load_spec(str(ROOT / "configs" / "campaign" / f"{kampanya}.yaml"))
    sc = next(s for s in spec["scenarios"] if s["key"] == "det")
    cfg = RC.scenario_config(spec, sc)
    res = d.solve_dp_rl_space(cfg)
    sp, ph = res.spec, res.spec.ph
    m1, p, sup, col = ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)
    orders = set(ph.order_days)
    rows, total = [], 0.0
    for t in range(ph.T):
        act = res.policy.get((t, m1, p, sup, col), d.WAIT)
        ext = d._apply_action(sp, t, m1, col, act)
        q = 1 if t in orders else 0
        n = d._day_events(sp, t, m1, p, sup, ext, q)
        total += n[4]
        rows.append({"gun": t, "once": [m1, p, list(sup), list(col)],
                     "karar": "ikame" if act == d.SUBSTITUTE else "bekle",
                     "karar_verilebilir": bool(sp.rl_can_act(t)), "istenen": int(ext[-1]), "siparis": q,
                     "sevk": int(n[5]), "sonra": [n[0], n[1], list(n[2]), list(n[3])], "maliyet": round(n[4], 6),
                     "pencere": bool(sp.window_open(t))})
        m1, p, sup, col = n[:4]
    n_firms = int(ph.n_firms)
    env = d.drive_env(res, cfg, seed=0)
    return {"kampanya": kampanya, "senaryo": f"det ({kampanya}.yaml)", "p_yenileme": sp.p_rule,
            "firma_toplam": round(total, 6), "ag_toplam": round(total * n_firms, 6), "dp_deger": res.total,
            "ortam_maliyeti": env["total_cost"], "ortam_df": env["df"],
            "ortam_ikame_birimi": env["substitute_units"], "ortam_kayip_siparis": env["lost_orders"],
            "durum_uyusmazligi": len(env["state_mismatches"]),
            "ikame_karari_gunu": sum(r["karar"] == "ikame" for r in rows),
            "ikame_gunleri": [r["gun"] for r in rows if r["karar"] == "ikame"],
            "parametreler": {"s": sp.s, "S": sp.S, "lt_ff": ph.lt_ff, "lt_sf": ph.lt_sf, "init": ph.init,
                             "h": ph.h, "kayip": ph.p, "prim": ph.g, "lambda": ph.lam}, "gunler": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="g10", choices=sorted(PIN))
    ap.add_argument("--gunler", default="55-80")
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    a = ap.parse_args()
    g0, g1 = (int(x) for x in a.gunler.split("-"))
    meta = gecis_ornegi(a.kampanya)
    pin = PIN[a.kampanya]
    for ad in ("ag_toplam", "dp_deger", "ortam_maliyeti"):
        if abs(meta[ad] - pin) > 1e-6:
            raise SystemExit(f"{ad} için hesaplanan değer {meta[ad]}, kayıtlı değer ise {pin}.")
    if meta["durum_uyusmazligi"]:
        raise SystemExit(f"Ortamda {meta['durum_uyusmazligi']} durum uyuşmazlığı bulundu.")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ad = DOSYA[a.kampanya]
    (out / f"{ad}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Kısıtlı DP geçiş örneği (deterministik, {a.kampanya}, firma 0)", "",
          f"Ağın toplam maliyeti {meta['ag_toplam']:.1f}. Üç özdeş firmanın her biri için maliyet {meta['firma_toplam']:.1f}. "
          f"Politika ortamda uygulandığında maliyet {meta['ortam_maliyeti']:.1f}, zamanında karşılanan sipariş sayısı (DF) {meta['ortam_df']}, ikame miktarı "
          f"{meta['ortam_ikame_birimi']}, kayıp sipariş {meta['ortam_kayip_siparis']}, durum uyuşmazlığı "
          f"{meta['durum_uyusmazligi']}. Ürün stoku kuralı: {meta['p_yenileme']}.", "",
          "| Gün | Önce (M, P, tedarik, iş birliği) | Karar verilebilir mi? | Karar | İstenen | Sipariş | Sevk | Sonra | Maliyet |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in meta["gunler"]:
        if g0 <= r["gun"] <= g1:
            md.append(f"| {r['gun']} | {tuple(r['once'][:2])} {r['once'][2]} {r['once'][3]} | "
                      f"{'evet' if r['karar_verilebilir'] else 'hayır'} | {r['karar']} | {r['istenen']} | "
                      f"{r['siparis']} | {r['sevk']} | {tuple(r['sonra'][:2])} {r['sonra'][2]} {r['sonra'][3]} | "
                      f"{r['maliyet']:.1f} |")
    (out / f"{ad}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Ağın toplam maliyeti {meta['ag_toplam']:.1f}. Rapor dosyası {out / (ad + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
