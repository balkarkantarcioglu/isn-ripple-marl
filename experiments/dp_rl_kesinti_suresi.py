"""Kesinti süresini önceden bilmenin maliyete etkisini ölçer.
Her süre için kısıtlı DP politikasını yeniden çözer ve farklı süreler için bulunan politikalarla karşılaştırır."""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import olcum_ortak as O  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
TEMEL = 60


def dunya(d: int):
    """Verilen kesinti süresi için ortamı ve kısıtlı DP modelini hazırlar."""
    from isn_ripple.baselines.dp_rl_space import rl_spec_from_cfg
    cfg, _, ev = O.senaryo_cfg("emp")
    cfg = copy.deepcopy(cfg)
    cfg["disrupsiyon"]["disrupt_recovery_duration"] = int(d)
    try:
        return cfg, rl_spec_from_cfg(cfg), None, False
    except NotImplementedError:
        c2 = copy.deepcopy(cfg)
        c2["envanter"]["toparlanma_kontrolu"] = False      # Toparlanma denetimi yalnızca model tanımı oluşturulurken kapatılır.
        sp = rl_spec_from_cfg(c2)
        return cfg, sp, olay_uret(sp), True


def olay_uret(sp):
    """Toparlanma gününde malzeme stoku alt sınırı aşmıyorsa stoku hedefe tamamlayacak siparişi ekler.
    Bu hesap, o gün müşteri siparişi ve yolda tedarik olmadığı varsayımına dayanır."""
    from isn_ripple.baselines.dp_rl_space import _day_events
    ph = sp.ph
    R = ph.d_start + ph.d_dur
    assert sp.p_rule == "hedefe_tamamla", "Toparlanma işlemi yalnızca hedefe_tamamla kipinde doğrulandı."
    assert R not in set(ph.order_days), "Toparlanma günü sipariş gününe denk geldiğinde bu işlem uygulanamaz."
    assert R + ph.lt_sf < ph.T

    def olay(sp_, t, m1, p, sup, col, q):
        out = _day_events(sp_, t, m1, p, sup, col, q)
        if t == R:
            assert q == 0 and tuple(sup) == (0, 0), "Toparlanma gününde beklenmeyen bir durum oluştu."
            if m1 <= sp_.s:
                return out[0], out[1], (out[2][0], sp_.S - m1), out[3], out[4], out[5]
        return out
    return olay


def _bolum(cfg, fn, s):
    import run_campaign as RC
    e = RC._episode_parallel(cfg, fn, s, "local", True)
    return float(e["cost"]), float(e["sub_units"]), float(e["lost_orders"])


def _is(d_w):
    """Tüm politikaları aynı kesinti süresinde değerlendirir."""
    import run_campaign as RC
    sureler = _SURE
    cfg, sp, olay, sarma = dunya(d_w)
    ph = sp.ph
    _, _, ev = O.senaryo_cfg("emp")
    out = {"dunya": d_w, "sarmalayici": sarma, "toparlanma_gunu": ph.d_start + ph.d_dur, "politikalar": {}, "kurallar": {}}
    for ad, fn in [("bekleme", RC._ref_policy("B0_noop")[0]), ("acgozlu", RC._ref_policy("B2_greedy_substitute")[0]),
                   ("esik_k2", RC._esik_policy("ikame", 2))]:
        r = np.array([_bolum(cfg, fn, s) for s in ev])
        out["kurallar"][ad] = {"ort": float(r[:, 0].mean()), "ikame_birimi": float(r[:, 1].mean()),
                               "kayip_siparis": float(r[:, 2].mean()), "maliyetler": r[:, 0].tolist()}
    kendi = None
    for d_p in sureler:
        _, sp_p, olay_p, _ = dunya(d_p)
        res, _ = O.dp_rl_coz(dunya(d_p)[0], sp=sp_p, olay=olay_p)
        fn = O.tablo_fn(res.policy)
        r = np.array([_bolum(cfg, O.ortam_politikasi(fn, ph), s) for s in ev])
        m = np.array(O.modelde_olc(cfg, fn, sp, ev, olay=olay))
        ziy = {}
        kes = O.model_yayilim(fn, sp, res.pmf, olay=olay, ziyaret=ziy)
        from isn_ripple.baselines.dp_rl_space import _apply_action
        gun = {}
        for (t, m1, p, sup, col), w in ziy.items():
            if fn(t, m1, p, sup, col) and _apply_action(sp, t, m1, col, 1)[-1] > 0:
                gun[t] = gun.get(t, 0.0) + w
        out["politikalar"][str(d_p)] = {
            "cozum_beklenen_kendi_dunyasinda": float(res.total),
            "ort": float(r[:, 0].mean()), "yg95": O.ortalama_ga(r[:, 0])["yg95"],
            "ikame_birimi": float(r[:, 1].mean()), "kayip_siparis": float(r[:, 2].mean()),
            "kesin_beklenen": kes, "ortam_model_en_buyuk_fark": float(np.max(np.abs(r[:, 0] - m))),
            "istek_olasiligi_gun": {str(t): round(w, 6) for t, w in sorted(gun.items())},
            "son_istek_gunu": max(gun) if gun else None,
            "beklenen_istek_sayisi": float(sum(gun.values()) * ph.n_firms),
            "maliyetler": r[:, 0].tolist()}
        if d_p == d_w:
            kendi = r[:, 0]
    for d_p in sureler:
        x = out["politikalar"][str(d_p)]
        f = np.array(x["maliyetler"]) - kendi
        x["fark_kendi_cozumune"] = float(f.mean())
        x["fark_yg95"] = O.ortalama_ga(f)["yg95"]
        x["fark_kesin"] = x["kesin_beklenen"] - out["politikalar"][str(d_w)]["kesin_beklenen"]
        x["fark_kesin_yuzde"] = 100.0 * x["fark_kesin"] / out["politikalar"][str(d_w)]["kesin_beklenen"]
    for k in out["kurallar"].values():
        f = np.array(k["maliyetler"]) - kendi
        k["fark_kendi_cozumune"] = float(f.mean())
        k["fark_yg95"] = O.ortalama_ga(f)["yg95"]
    return d_w, out


_SURE = [30, 40, 60, 80]


def _baslat(sure):
    global _SURE
    _SURE = sure


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--sure", nargs="+", type=int, default=[30, 40, 60, 80])
    a = ap.parse_args()
    sure = sorted(set(a.sure) | {TEMEL})
    _baslat(sure)
    import multiprocessing as mp
    if a.isci > 1:
        with mp.get_context("spawn").Pool(a.isci, initializer=_baslat, initargs=(sure,)) as h:
            R = dict(h.map(_is, sure, chunksize=1))
    else:
        R = dict(_is(d) for d in sure)
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "kesinti_suresi.json").write_text(json.dumps({str(k): v for k, v in R.items()}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    t = O.tr
    L = ["# Kesinti takvimini bilmenin değeri", "",
         "Ana senaryoda (g10 emp) kesinti 58. gün başlar. Yalnızca sipariş miktarı rastgele değişir. Değerlendirmede "
         "0-299 numaralı talep gerçekleşmeleri kullanılır. Ortam sonuçları ortalama ve %95 güven aralığıyla verilir. Farklar eşli hesaplanır. "
         "Kesin sonuçlar modelin beklenen değerleridir.", "",
         f"## {TEMEL} günlük kesinti için belirlenen politikanın farklı kesinti sürelerindeki maliyeti", "",
         f"| Kesinti süresi | Toparlanma günü | Süreye özgü kısıtlı DP (ortam) | {TEMEL} günlük politika (ortam) | Fark (eşli) | "
         f"Süreye özgü kısıtlı DP (kesin) | {TEMEL} günlük politika (kesin) | Fark (kesin) | Fark % | "
         f"İkame birimi: süreye özgü / {TEMEL} günlük | Son istek günü: süreye özgü / {TEMEL} günlük |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in sure:
        r = R[d]
        k, x = r["politikalar"][str(d)], r["politikalar"][str(TEMEL)]
        L.append(f"| {d} | {r['toparlanma_gunu']} | {t(k['ort'])} ± {t(k['yg95'])} | {t(x['ort'])} ± {t(x['yg95'])} | "
                 f"{t(x['fark_kendi_cozumune'])} ± {t(x['fark_yg95'])} | {t(k['kesin_beklenen'], 2)} | {t(x['kesin_beklenen'], 2)} | "
                 f"{t(x['fark_kesin'], 2)} | {t(x['fark_kesin_yuzde'], 2)} | {t(k['ikame_birimi'], 2)} / {t(x['ikame_birimi'], 2)} | "
                 f"{k['son_istek_gunu']} / {x['son_istek_gunu']} |")
    L += ["", "## Kesin beklenen maliyet (satırlarda politikanın dayandığı süre, sütunlarda gerçekleşen kesinti süresi)", "",
          "| Politikanın dayandığı süre / Gerçekleşen süre | " + " | ".join(str(d) for d in sure) + " |", "|---|" + "---|" * len(sure)]
    for dp in sure:
        L.append(f"| {dp} günlük | " + " | ".join(t(R[dw]["politikalar"][str(dp)]["kesin_beklenen"], 1) for dw in sure) + " |")
    L += ["", "Her sütunda, gerçekleşen süreye özgü çözümün beklenen maliyeti çıkarılmıştır.", "",
          "| Politikanın dayandığı süre / Gerçekleşen süre | " + " | ".join(str(d) for d in sure) + " |", "|---|" + "---|" * len(sure)]
    for dp in sure:
        L.append(f"| {dp} günlük | " + " | ".join(t(R[dw]["politikalar"][str(dp)]["fark_kesin"], 1) for dw in sure) + " |")
    L += ["", "## Takvimi kullanmayan kurallar (ortam, 0-299)", "",
          "| Kesinti süresi | Müdahalesiz politika | Koşulsuz ikame | Ertelemeli ikame (ana senaryoda seçilen k = 2) | Ertelemeli ikame (k = 2) ile süreye özgü kısıtlı DP arasındaki maliyet farkı (eşli) |",
          "|---|---|---|---|---|"]
    for d in sure:
        k = R[d]["kurallar"]
        L.append(f"| {d} | {t(k['bekleme']['ort'])} | {t(k['acgozlu']['ort'])} | {t(k['esik_k2']['ort'])} | "
                 f"{t(k['esik_k2']['fark_kendi_cozumune'])} ± {t(k['esik_k2']['fark_yg95'])} |")
    L += ["", "## Sağlama", "",
          "| Kesinti süresi | Toparlanma işlemi uygulandı mı? | Tüm politikalar ve talep gerçekleşmeleri içinde ortam ile model arasındaki en büyük maliyet farkı |",
          "|---|---|---|"]
    for d in sure:
        mx = max(x["ortam_model_en_buyuk_fark"] for x in R[d]["politikalar"].values())
        L.append(f"| {d} | {'evet' if R[d]['sarmalayici'] else 'hayır'} | {mx:.1e} |")
    (od / "dp_rl_kesinti_suresi.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
