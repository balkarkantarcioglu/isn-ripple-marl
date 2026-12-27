"""Tedarikin stoka giriş sırasının serbest DP maliyetine etkisini ölçer.
Ortamda önce iş birliği yoluyla gelen malzeme stoka girer. Müşteri siparişinden sonra tedarikçiden gelen malzeme eklenir."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

DEFAULT = ["det", "emp", "poisson", "partial", "lam0", "lam2", "lam4", "lam6", "lam12"]
KALEM = [("hold", "stok taşıma"), ("lost", "kayıp satış cezası"), ("sub", "ikame primi"),
         ("via", "yaşayabilirlik cezası (λ)"), ("lost_orders", "kayıp sipariş (adet)"),
         ("sup_units", "tedarik birimi"), ("sub_units", "ikame birimi"), ("shipped", "sevk edilen birim")]


def _f(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import run_campaign as RC
    from isn_ripple.baselines.dp_central import expected_breakdown, solve_dp_central
    from isn_ripple.baselines.dp_rl_space import solve_dp_rl_space
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "configs" / "campaign" / "g9.yaml"))
    ap.add_argument("--scenarios", nargs="*", default=DEFAULT)
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    a = ap.parse_args()
    spec = RC.load_spec(a.spec)
    res = {"spec": str(pathlib.Path(a.spec).resolve().relative_to(ROOT)).replace("\\", "/"),
           "aciklama": "once = tedarik varışı siparişten önce (dp_central varsayılanı); ortam = siparişten "
                       "sonra (ortam ve kısıtlı DP sırası). Değerler 3 firmanın toplamı, stokastikte beklenen değer.",
           "senaryolar": {}}
    for key in a.scenarios:
        sc = next(s for s in spec["scenarios"] if s["key"] == key)
        cfg = RC.scenario_config(spec, sc)
        r0 = solve_dp_central(cfg)
        r1 = solve_dp_central(cfg, varis_siparisten_sonra=True)
        f0 = solve_dp_central(cfg, ship_rule="free").total
        f1 = solve_dp_central(cfg, ship_rule="free", varis_siparisten_sonra=True).total
        rl = solve_dp_rl_space(cfg).total
        b0, b1 = expected_breakdown(r0), expected_breakdown(r1)
        for b, r in ((b0, r0), (b1, r1)):
            assert abs(b["toplam"] - r.total) < 1e-3, (key, b["toplam"], r.total)
        ph = r0.physics
        res["senaryolar"][key] = {
            "label": sc.get("label", key), "stochasticity": sc["stochasticity"], "kural": ph.rule,
            "lambda": ph.lam, "p": ph.p, "h": ph.h, "g": ph.g, "pmf": {str(k): v for k, v in r0.pmf.items()},
            "serbest_dp_once_sirasi": r0.total, "serbest_dp_ortam_sirasi": r1.total,
            "fark_ortam_eksi_once": round(r1.total - r0.total, 4),
            "serbest_dp_sevk_karar_once_sirasi": f0, "serbest_dp_sevk_karar_ortam_sirasi": f1,
            "dp_rl": rl,
            "dp_rl_eksi_serbest_once": round(rl - r0.total, 4),
            "dp_rl_eksi_serbest_ortam": round(rl - r1.total, 4),
            "ayrisim_once_sirasi": b0, "ayrisim_ortam_sirasi": b1}
        print(key, r0.total, r1.total, f0, f1, rl, flush=True)

    S = res["senaryolar"]
    L = ["# Tedarikin stoka giriş zamanının serbest DP maliyetine etkisi", "",
         "Tablo g9 için 3 firmanın toplam maliyetini gösterir. Stokastik senaryolarda beklenen maliyet kullanılır. "
         "**Önce** sütunlarında tedarik siparişten önce stoka girer (`dp_central` varsayılanı). "
         "**Sonra** sütunlarında önce iş birliğiyle gelen malzeme stoka girer, ardından sipariş işlenir ve son olarak tedarik stoka girer "
         "(`varis_siparisten_sonra=True`). Ortam ve kısıtlı DP de bu sırayı izler. Stok yeterliyse sevk zorunludur (`auto`). "
         "Yalnızca “Sevk kararı” sütunlarında serbest DP sevk edip etmemeyi de seçer (`free`).", "",
         "| Senaryo | λ | Serbest DP (önce) | Serbest DP (sonra) | Fark (sonra − önce) | Sevk kararı (önce) | Sevk kararı (sonra) | Kısıtlı DP | Kısıtlı DP − serbest DP (önce) | Kısıtlı DP − serbest DP (sonra) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in S.items():
        L.append(f"| {k} | {_f(r['lambda'])} | {_f(r['serbest_dp_once_sirasi'])} | {_f(r['serbest_dp_ortam_sirasi'])} | "
                 f"{_f(r['fark_ortam_eksi_once'])} | {_f(r['serbest_dp_sevk_karar_once_sirasi'])} | "
                 f"{_f(r['serbest_dp_sevk_karar_ortam_sirasi'])} | {_f(r['dp_rl'])} | "
                 f"{_f(r['dp_rl_eksi_serbest_once'])} | {_f(r['dp_rl_eksi_serbest_ortam'])} |")
    L += ["", "## Beklenen maliyet ve miktarlar (tedarik siparişten önce / sonra)", "",
          "| Senaryo | " + " | ".join(n for _, n in KALEM) + " |", "|---|" + "---|" * len(KALEM)]
    for k, r in S.items():
        cells = [f"{_f(r['ayrisim_once_sirasi'][c])} / {_f(r['ayrisim_ortam_sirasi'][c])}" for c, _ in KALEM]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Sonuçların yorumu", "",
          "* Deterministik senaryoda her iki sırada da maliyet geleceği bilen planlayıcının maliyetine eşittir (689,4). Maliyet kalemleri de aynıdır "
          "(stok taşıma 621,0, ikame primi 68,4, yaşayabilirlik cezası 0). q ≡ 1 iken en iyi politika stoku hiç sıfıra indirmez. "
          "O gün gelen malzemeye aynı günün siparişini karşılamak için gerek kalmaz.",
          "* Talep miktarı rastgele değiştiğinde tedarik siparişten sonra gelirse o günkü siparişte kullanılamaz ama gün sonu stokuna girer. "
          "Ya hep ya hiç kuralında stok yeterliyse sevk zorunludur. Tedarik siparişten önce gelirse "
          "büyük bir sipariş (q = 2, 3) gelen birimle birlikte tüm stoku tüketebilir. Bu durumda yaşayabilirlik cezası λ·Δ olur. "
          "Tedarik siparişten sonra gelirse ve mevcut stok yetmezse sipariş kaybedilir (p). Gelen birim stokta kalır. "
          "Böylece gün sonu stoku sıfıra düşmez. Bu sıra, küçük siparişi karşılayıp stoku tüketecek büyük siparişi "
          "geri çevirmeye olanak verir. Tedarik siparişten önce geldiğinde sevk kararı (`free`) bile talep görülmeden verildiği "
          "için bu ayrım yapılamaz. λ > p olduğunda tedarikin siparişten sonra gelmesi maliyeti düşürür. Ana senaryoda λ = 8 ve p = 5 iken "
          "yaşayabilirlik cezası azalır, kayıp satış ve tedarik maliyetleri artar.",
          "* λ = 0 ve 2 iken tedarikin siparişten sonra gelmesi daha pahalıdır. Gelen birim o günkü siparişe yetişmez. "
          "Bir gün önce gelirse stok taşıma maliyeti doğar. λ ≈ 4 iken maliyetler yaklaşık eşittir. λ ≥ 6 iken "
          "tedarikin siparişten sonra gelmesi daha ucuzdur.",
          "* İki sıradan hiçbiri diğerinin kısıtlarını bütünüyle gevşetmez. Tedarik siparişten önce geldiğinde serbest DP maliyeti, "
          "ana senaryo dahil λ > p olan stokastik senaryolarda ortamda geleceği bilmeden uygulanabilen politikaların maliyeti için alt sınır oluşturmaz. "
          "Bu politikaların en düşük maliyetini serbest DP'nin “sonra” sütunu gösterir. Kısıtlı DP ile serbest DP arasındaki "
          "maliyet farkı da buna göre değişir" + (f" (ana senaryoda {_f(S['emp']['dp_rl_eksi_serbest_once'])} yerine "
          f"{_f(S['emp']['dp_rl_eksi_serbest_ortam'])} olur)" if "emp" in S else "") + ". Kısıtlı DP ortamın "
          "sırasını izlediği için maliyeti değişmez.",
          "* Geleceği bilen planlayıcı tedariki siparişten önce stoka ekler. `IM[t]` aynı gün gelen "
          "`sup[t]` miktarını içerir ve sevk bu stoktan yapılır. Planlayıcı talebi önceden bilir ve sevki kendisi belirler "
          "(`ship_rule=\"free\"`). Bu yüzden sipariş miktarına göre sevki reddetmek için tedarikin sonradan gelmesine gerek duymaz. "
          "Tedarikin siparişten önce gelmesi planlayıcı için ortamın kısıtlarını gevşetir. Bu nedenle planlayıcının maliyeti "
          "geçerli bir alt sınırdır.",
          "* İkame kapasitesi sınırlı senaryolar (hard1..3) ortak DP gerektirir. Uyum süresi olan senaryolarda serbest DP tanımlı değildir. Bu iki grup inceleme dışındadır."]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dp_olay_sirasi.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "dp_olay_sirasi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
