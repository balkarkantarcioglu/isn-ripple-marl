"""Kısıtlı DP politikasının hangi stok düzeylerinde ikame seçtiğini inceler.
Sipariş döneminin her günü için ayrı eşik kullanan kuralları karşılaştırır."""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import olcum_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

IZGARA_A = [0, 1, 2, 3, 4, 5, 6, 7, 8, "hep"]
IZGARA_B_K = [0, 1, 2, 3, 4, "hep"]
IZGARA_B_SON = [110, 111, 112, 113, 114, 115]


def faz_esik_policy(ks, son_gun=None):
    """Eşiği günün sipariş dönemindeki yerine göre seçer ve belirtilen son günden sonra bekler."""
    import run_campaign as RC
    taban = {str(k): RC._esik_policy("ikame", k) for k in set(ks)}

    def fn(obs, env):
        if son_gun is not None and env.t > int(son_gun):
            return {a: env.code_for("wait") for a in env.agents}
        return taban[str(ks[int(env.t) % int(env.demand_period)])](obs, env)
    return fn


def kural_model_fn(ks, son_gun, periyot):
    """Güne bağlı eşik kuralını kısıtlı DP modeline uyarlar."""
    def fn(t, m1, p, sup, col):
        if son_gun is not None and t > int(son_gun):
            return 0
        k = ks[t % periyot]
        return int(k == "hep" or (m1 + p) <= int(k))
    return fn


def _ad(ks, son):
    return ",".join(str(k) for k in ks) + "|" + ("yok" if son is None else str(son))


def _coz(ad):
    a, b = ad.split("|")
    return [k if k == "hep" else int(k) for k in a.split(",")], (None if b == "yok" else int(b))


def _ayar_is(ad):
    import run_campaign as RC
    cfg, tun, _ = O.senaryo_cfg("emp")
    ks, son = _coz(ad)
    return ad, [float(RC._episode_parallel(cfg, faz_esik_policy(ks, son), s, "local", True)["cost"]) for s in tun]


def _deger_is(arg):
    ad, tur = arg
    import run_campaign as RC
    cfg, _, ev = O.senaryo_cfg("emp")
    if tur == "kural":
        ks, son = _coz(ad)
        fn = faz_esik_policy(ks, son)
    elif tur == "b5":
        fn = RC._esik_policy("ikame", int(ad))
    elif tur == "acgozlu":
        fn = RC._ref_policy("B2_greedy_substitute")[0]
    else:
        res, _ = O.dp_rl_coz(cfg)
        return ad, O.ortamda_olc(cfg, O.tablo_fn(res.policy), res.spec.ph, ev)
    return ad, [float(RC._episode_parallel(cfg, fn, s, "local", True)["cost"]) for s in ev]


def yapi(cfg) -> tuple[dict, dict]:
    res, Q = O.dp_rl_coz(cfg)
    sp, ph = res.spec, res.spec.ph
    periyot = ph.order_days[1] - ph.order_days[0]
    ziy = {}
    O.model_yayilim(O.tablo_fn(res.policy), sp, res.pmf, ziyaret=ziy)
    gunler = sorted({k[0] for k, (_, qs) in Q.items() if qs is not None})
    satirlar, sekil = [], []
    tek_esik_ihlali, yoldaki_ihlal = [], []
    kutle_karar = kutle_yolda = kutle_ikame = kutle_ikame_m1 = 0.0
    for t in gunler:
        grup = {}
        for (tt, m1, p, sup, col), (qw, qs) in Q.items():
            if tt != t or qs is None:
                continue
            w = ziy.get((tt, m1, p, sup, col), 0.0)
            assert sup == (0, 0), "Karar anında tedarikçiden beklenen malzeme yolda."
            y = m1 + p
            assert y not in grup.setdefault(col, {}), "Aynı gün, yoldaki miktar ve toplam stok için iki durum bulundu."
            grup[col][y] = (qs - qw, w, m1)
            kutle_karar += w
            if sum(col) > 0:
                kutle_yolda += w
            if qs < qw - 1e-12:
                kutle_ikame += w
                if m1 > 0:
                    kutle_ikame_m1 += w
        esikler = {}
        for col, d in grup.items():
            ys = sorted(d)
            ik = [y for y in ys if d[y][0] < -1e-12]
            k = max(ik) if ik else None
            # Eşiğin altında beklemenin daha ucuz olması tek eşik varsayımını bozar.
            ihl = [y for y in ys if k is not None and y < k and d[y][0] > 1e-12]
            if ihl:
                (tek_esik_ihlali if sum(col) == 0 else yoldaki_ihlal).append({"gun": t, "yoldaki": list(col), "y": ihl})
            esikler[col] = (k, min(ys), max(ys))
        bos = tuple([0] * ph.lt_ff)
        k0 = esikler[bos][0] if bos in esikler else None
        d0 = grup.get(bos, {})
        yolda = []
        for col, (k, lo, hi) in sorted(esikler.items()):
            if sum(col) == 0:
                continue
            kalan = next(i for i, q in enumerate(col) if q > 0)
            yolda.append({"varisa_kalan_gun": kalan, "miktar": int(sum(col)), "esik": k, "y_alt": lo, "y_ust": hi,
                          "olasilik": float(sum(v[1] for v in grup[col].values()))})
        satirlar.append({"gun": t, "faz": t % periyot, "kalan_gun": ph.T - t,
                         "esik_yolda_yok": k0, "y_aralik": [min(d0), max(d0)] if d0 else None,
                         "olasilik_karar": float(sum(v[1] for v in d0.values())),
                         "olasilik_ikame": float(sum(v[1] for v in d0.values() if v[0] < -1e-12)),
                         "yoldaki_varken": yolda})
        sekil.append({"gun": t, "faz": t % periyot, "esik": k0,
                      "y": sorted(d0), "q_fark": [round(d0[y][0], 4) for y in sorted(d0)],
                      "olasilik": [round(d0[y][1], 6) for y in sorted(d0)]})
    faz = {}
    for r in satirlar:
        faz.setdefault(r["faz"], {}).setdefault(str(r["esik_yolda_yok"]), []).append(r["gun"])
    yol = {}
    for r in satirlar:
        for x in r["yoldaki_varken"]:
            yol.setdefault((r["faz"], x["varisa_kalan_gun"], x["miktar"]), {}).setdefault(str(x["esik"]), []).append(r["gun"])
    ozet = {"s": sp.s, "S": sp.S, "periyot": periyot, "kesinti": [ph.d_start, ph.d_start + ph.d_dur],
            "ikame_teslim_suresi": ph.lt_ff, "ufuk": ph.T,
            "beklenen_kesin": res.total, "durum_sayisi": res.n_states,
            "karar_gunleri": [gunler[0], gunler[-1]], "gunler": satirlar, "faz_esik": faz,
            "yoldaki_esik": [{"faz": f, "varisa_kalan_gun": kg, "miktar": mk, "esik_gunleri": v}
                             for (f, kg, mk), v in sorted(yol.items())],
            "tek_esik_ihlali_yolda_yok": tek_esik_ihlali, "tek_esik_ihlali_yolda_var": yoldaki_ihlal,
            "kutle": {"etkili_karar_durumu_gun": kutle_karar, "bunun_yolda_ikame_olan": kutle_yolda,
                      "ikame_secilen": kutle_ikame, "ikame_secilen_m1_pozitif": kutle_ikame_m1}}
    return ozet, {"aciklama": "Her karar günü için, yolda birim yokken toplam stoka (y = m1 + p) göre "
                              "Q_ikame - Q_bekle (negatif: ikame daha iyi), en iyi politika altında o duruma "
                              "karar anında gelinme olasılığı ve eşik (ikame seçilen en büyük y).",
                  "gunler": sekil}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--sure", type=float, default=500.0, help="Izgara araması için süre sınırı (saniye). Süre dolduğunda program 3 koduyla çıkar.")
    a = ap.parse_args()
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    cfg, tun, ev = O.senaryo_cfg("emp")
    t_bas = time.time()

    Y, sekil = yapi(cfg)
    (od / "yapi.json").write_text(json.dumps(Y, ensure_ascii=False, indent=1), encoding="utf-8")
    (od / "yapi_sekil.json").write_text(json.dumps(sekil, ensure_ascii=False, indent=1), encoding="utf-8")
    periyot = Y["periyot"]

    adlar_a = [_ad(ks, None) for ks in itertools.product(IZGARA_A, repeat=periyot)]
    adlar_b = [_ad(ks, son) for ks in itertools.product(IZGARA_B_K, repeat=periyot) for son in IZGARA_B_SON]
    onb = od / "ayar_onbellek.json"
    C = json.loads(onb.read_text(encoding="utf-8")) if onb.exists() else {}
    eksik = [x for x in adlar_a + adlar_b if x not in C]
    import multiprocessing as mp
    if eksik:
        with mp.get_context("spawn").Pool(a.isci) as havuz:
            for i, (ad, cs) in enumerate(havuz.imap_unordered(_ayar_is, eksik, chunksize=4)):
                C[ad] = cs
                if time.time() - t_bas > a.sure:
                    havuz.terminate()
                    break
        onb.write_text(json.dumps(C), encoding="utf-8")
        kalan = [x for x in adlar_a + adlar_b if x not in C]
        if kalan:
            print(f"Izgara aramasında {len(C)} / {len(adlar_a) + len(adlar_b)} birleşim tamamlandı. Devam etmek için aynı komutu çalıştırın.")
            return 3

    def sec(adlar):
        ort = {x: float(np.mean(C[x])) for x in adlar}
        en = min(adlar, key=lambda x: ort[x])          # Maliyetler eşitse ilk aday seçilir.
        return en, ort

    en_a, ort_a = sec(adlar_a)
    en_b, ort_b = sec(adlar_a + adlar_b)
    tek = {str(k): ort_a[_ad([k] * periyot, None)] for k in IZGARA_A}
    en_tek = min(IZGARA_A, key=lambda k: tek[str(k)])

    # Sipariş döneminin her günü için en sık görülen eşik seçilir.
    dp_ks = []
    for f in range(periyot):
        d = {k: len(v) for k, v in Y["faz_esik"][f].items() if k != "None"}
        dp_ks.append(int(max(d, key=d.get)))
    dp_son = max(r["gun"] for r in Y["gunler"] if r["esik_yolda_yok"] is not None)
    ad_dp = _ad(dp_ks, dp_son)
    ad_dp0 = _ad(dp_ks, None)

    isler = [("dp_rl", "dp"), ("acgozlu", "acgozlu"), (str(en_tek), "b5")]
    for x in dict.fromkeys([en_a, en_b, ad_dp0, ad_dp]):
        isler.append((x, "kural"))
    E = dict(O.parcala_calistir(_deger_is, isler, a.isci))
    dp = np.array(E["dp_rl"])
    b5 = np.array(E[str(en_tek)])
    aralik = float(b5.mean() - dp.mean())

    from isn_ripple.baselines.dp_rl_space import rl_spec_from_cfg
    from isn_ripple.baselines.dp_central import demand_pmf
    sp, pmf = rl_spec_from_cfg(cfg), demand_pmf(cfg)
    kesin_b5 = O.model_yayilim(kural_model_fn([en_tek] * periyot, None, periyot), sp, pmf)
    kesin_dp = Y["beklenen_kesin"]

    def satir(ad, etiket, ayarli):
        c = np.array(E[ad])
        ks, son = _coz(ad)
        kes = O.model_yayilim(kural_model_fn(ks, son, periyot), sp, pmf)
        f_b5, f_dp = b5 - c, c - dp
        return {"kural": etiket, "parametre": ad, "ayar_cekilisinde_secildi": ayarli,
                "ayar_ort": float(np.mean(C[ad])) if ad in C else None,
                "deger_ort": float(c.mean()), "deger_yg95": O.ortalama_ga(c)["yg95"],
                "b5_farki": float(f_b5.mean()), "b5_farki_yg95": O.ortalama_ga(f_b5)["yg95"],
                "dp_rl_farki": float(f_dp.mean()), "dp_rl_farki_yg95": O.ortalama_ga(f_dp)["yg95"],
                "kapanan_oran": float(f_b5.mean() / aralik),
                "kesin_beklenen": kes, "kesin_kapanan_oran": float((kesin_b5 - kes) / (kesin_b5 - kesin_dp))}

    kurallar = [satir(en_a, "faza bağlı eşik (k0, k1, k2)", True),
                satir(en_b, "faza bağlı eşik + son istek günü", True),
                satir(ad_dp0, "DP tablosundan okunan faz eşikleri (ayarsız)", False),
                satir(ad_dp, "DP tablosundan okunan faz eşikleri + son gün (ayarsız)", False)]
    # Beklenen maliyet talep örneklemesi yapılmadan hesaplanır.
    kes_tum = {x: O.model_yayilim(kural_model_fn(*_coz(x), periyot), sp, pmf) for x in adlar_a + adlar_b}
    en_kes_a = min(adlar_a, key=lambda x: kes_tum[x])
    en_kes_b = min(adlar_a + adlar_b, key=lambda x: kes_tum[x])
    K = {"izgara_a": {"faz_basina": [str(k) for k in IZGARA_A], "boyut": len(adlar_a)},
         "izgara_b": {"faz_basina": [str(k) for k in IZGARA_B_K], "son_gun": IZGARA_B_SON, "boyut": len(adlar_b)},
         "ayar_cekilisleri": [tun[0], tun[-1], len(tun)], "deger_cekilisleri": [ev[0], ev[-1], len(ev)],
         "tek_esik": {"ayar_tablosu": tek, "secilen_k": str(en_tek), "deger_ort": float(b5.mean()),
                      "deger_yg95": O.ortalama_ga(b5)["yg95"], "kesin_beklenen": kesin_b5},
         "dp_rl": {"deger_ort": float(dp.mean()), "deger_yg95": O.ortalama_ga(dp)["yg95"], "kesin_beklenen": kesin_dp},
         "acgozlu": {"deger_ort": float(np.mean(E["acgozlu"]))},
         "aralik_b5_dp_rl": aralik, "aralik_yg95": O.ortalama_ga(b5 - dp)["yg95"],
         "kesin_aralik": kesin_b5 - kesin_dp,
         "kurallar": kurallar,
         "ayar_ilk10_a": sorted(((x, ort_a[x]) for x in adlar_a), key=lambda z: z[1])[:10],
         "ayar_ilk10_b": sorted(((x, ort_b[x]) for x in adlar_a + adlar_b), key=lambda z: z[1])[:10],
         "kesin_en_iyi_a": [en_kes_a, kes_tum[en_kes_a]], "kesin_en_iyi_b": [en_kes_b, kes_tum[en_kes_b]],
         "ayarda_secilenin_kesin_sirasi_a": int(sorted(kes_tum[x] for x in adlar_a).index(kes_tum[en_a]) + 1),
         "maliyetler": {k: [float(x) for x in v] for k, v in E.items()}}
    (od / "kural.json").write_text(json.dumps(K, ensure_ascii=False, indent=1), encoding="utf-8")

    t = O.tr
    L = ["# Kısıtlı DP politikasının yapısı ve faza bağlı eşik", "",
         f"Ana senaryo (g10 emp). s = {Y['s']}, S = {Y['S']}, talep dönemi {periyot} gün (faz 0 = sipariş günü), "
         f"kesinti {Y['kesinti'][0]}-{Y['kesinti'][1]}, ikame teslim süresi {Y['ikame_teslim_suresi']} gün, ufuk {Y['ufuk']}. "
         f"Kısıtlı DP için kesin beklenen maliyet {t(Y['beklenen_kesin'], 2)}. Modelde {Y['durum_sayisi']} durum var.", "",
         "## Politikanın yapısı", "",
         f"İkame eyleminin etkili olduğu (m1 + yoldaki ikame <= s) karar günleri: {Y['karar_gunleri'][0]}-{Y['karar_gunleri'][1]}. "
         "Yolda ikame yokken ikamenin seçildiği en yüksek toplam stok (m1 + p) eşik değeridir. `yok` ifadesi, o gün hiçbir "
         "stok düzeyinde ikame seçilmediğini gösterir.", "",
         "| Faz | Eşik: günler |", "|---|---|"]
    for f in range(periyot):
        parca = []
        for k, g in sorted(Y["faz_esik"][f].items()):
            parca.append(f"{'yok' if k == 'None' else k}: " + (f"{g[0]}-{g[-1]} ({len(g)} gün)" if len(g) > 3 else ", ".join(map(str, g))))
        L.append(f"| {f} | " + " ; ".join(parca) + " |")
    ku = Y["kutle"]
    L += ["", f"Tek eşik kuralı, eşiğin altında beklemek kesin olarak daha iyiyse ihlal edilir. Yolda ikame yokken ihlal görülen gün sayısı "
              f"{len(Y['tek_esik_ihlali_yolda_yok'])}. Yolda ikame varken {len(Y['tek_esik_ihlali_yolda_var'])} farklı gün ve yoldaki miktar birleşiminde ihlal görülür.",
          f"En iyi politika uygulandığında kararın etkili olduğu durumların olasılık kütlesi {t(ku['etkili_karar_durumu_gun'], 3)} firma-gündür. "
          f"Yolda ikame bulunan durumların payına {t(ku['bunun_yolda_ikame_olan'], 6)} firma-gün düşer. İkamenin seçildiği durumların toplamı "
          f"{t(ku['ikame_secilen'], 3)} firma-gündür. Bunun {t(ku['ikame_secilen_m1_pozitif'], 6)} firma-gününde malzeme stoku sıfırdan büyüktür.", "",
          "### Yolda ikame yokken günlük eşikler ve olasılıklar", "",
          "| Gün | Faz | Kalan gün | Eşik | Görülen toplam stok aralığı | Karar durumuna gelme olasılığı | İkame seçme olasılığı |",
          "|---|---|---|---|---|---|---|"]
    for r in Y["gunler"]:
        L.append(f"| {r['gun']} | {r['faz']} | {r['kalan_gun']} | {'yok' if r['esik_yolda_yok'] is None else r['esik_yolda_yok']} | "
                 f"{r['y_aralik'][0]}-{r['y_aralik'][1]} | {t(r['olasilik_karar'], 3)} | {t(r['olasilik_ikame'], 3)} |")
    L += ["", "Yolda ikame varken eşikler aşağıdaki gibidir. En iyi politika uygulandığında bu durumlara ulaşılmaz.", "",
          "| Faz | Varışa kalan gün | Yoldaki miktar | Eşik: gün sayısı |", "|---|---|---|---|"]
    for x in Y["yoldaki_esik"]:
        L.append(f"| {x['faz']} | {x['varisa_kalan_gun']} | {x['miktar']} | " +
                 " ; ".join(f"{'yok' if k == 'None' else k}: {len(g)}" for k, g in sorted(x["esik_gunleri"].items())) + " |")
    L += ["", "## İkame kurallarının karşılaştırılması", "",
          f"Ayar için kullanılan talep gerçekleşmeleri {tun[0]}-{tun[-1]} ({len(tun)}), değerlendirme için kullanılanlar {ev[0]}-{ev[-1]} ({len(ev)}). "
          f"Izgara A: faz başına {len(IZGARA_A)} değer ({len(adlar_a)} birleşim). Izgara B: A'ya ek olarak faz başına "
          f"{[str(k) for k in IZGARA_B_K]} ve son istek günü {IZGARA_B_SON} ({len(adlar_b)} birleşim).", "",
          f"Ertelemeli ikame: k = {en_tek}, {t(b5.mean())} ± {t(K['tek_esik']['deger_yg95'])}. Kısıtlı DP: {t(dp.mean())} ± "
          f"{t(K['dp_rl']['deger_yg95'])}. Fark {t(aralik)} ± {t(K['aralik_yg95'])} (eşli). Modelde kesin beklenen değerler: "
          f"{t(kesin_b5, 2)} ve {t(kesin_dp, 2)}, fark {t(kesin_b5 - kesin_dp, 2)}.", "",
          "| Kural | Parametre (k0,k1,k2 \\| son gün) | Ayarda seçildi | Ayar ort. | Değerlendirme ort. | Ertelemeli ikameye göre kazanç (eşli, ±%95) | Kısıtlı DP ile fark (eşli, ±%95) | Farkın kapanan kısmı | Kesin beklenen | Farkın kapanan kısmı (kesin) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in kurallar:
        L.append(f"| {r['kural']} | {r['parametre']} | {'evet' if r['ayar_cekilisinde_secildi'] else 'hayır'} | {t(r['ayar_ort'])} | "
                 f"{t(r['deger_ort'])} | {t(r['b5_farki'])} ± {t(r['b5_farki_yg95'])} | {t(r['dp_rl_farki'])} ± {t(r['dp_rl_farki_yg95'])} | "
                 f"%{t(100 * r['kapanan_oran'])} | {t(r['kesin_beklenen'], 2)} | %{t(100 * r['kesin_kapanan_oran'])} |")
    L += ["", "### Ayar verilerine göre en iyi 10 kural (A)", ""] + [f"- {x}: {t(v, 2)}" for x, v in K["ayar_ilk10_a"]]
    L += ["", "### Ayar verilerine göre en iyi 10 kural (A ve B birlikte)", ""] + [f"- {x}: {t(v, 2)}" for x, v in K["ayar_ilk10_b"]]
    L += ["", f"Modelin kesin beklenen maliyetine göre en iyi kurallar A'da {K['kesin_en_iyi_a'][0]} "
              f"({t(K['kesin_en_iyi_a'][1], 2)}), A ve B'de {K['kesin_en_iyi_b'][0]} ({t(K['kesin_en_iyi_b'][1], 2)}). "
              f"Ayar verileriyle seçilen A kuralının kesin değere göre sırası: {K['ayarda_secilenin_kesin_sirasi_a']}."]
    (od / "dp_rl_politika_yapisi.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
