"""Günlük kayıtlardan ikame isteklerinin zamanını ve miktarını çıkarır.
Siparişler üç günde bir gelir. İkame dört gün sürdüğü için siparişten iki gün sonra istenen malzeme sonraki sipariş gününde varır."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "src"), str(KOK / "experiments")]

POLITIKALAR = ["B2_greedy_substitute", "B5_esik_ikame", "B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde"]
S_UST, S_ALT, TESLIM = 4, 2, 4


def istekler(m1, eylem, kesinti):
    """Her istek için bölüm, gün, firma ve miktarı, ayrıca toplam bölüm ve firma sayılarını döndürür."""
    m1, eylem, kesinti = (np.asarray(x).astype(int) for x in (m1, eylem, kesinti))
    E, T, N = eylem.shape
    yolda = np.zeros((E, N), int)
    varan = np.zeros((T + TESLIM + 1, E, N), int)
    cik = []
    for t in range(T):
        if t:
            yolda -= varan[t - 1]
        konum = m1[:, t] + yolda
        ist = (eylem[:, t] == 3) & (konum <= S_ALT) & (kesinti[:, t].reshape(E, -1).any(1)[:, None])
        q = np.where(ist, S_UST - konum, 0)
        yolda += q
        varan[t + TESLIM] += q
        e, i = np.nonzero(ist)
        cik += list(zip(e.tolist(), [t] * len(e), i.tolist(), q[e, i].tolist()))
    return np.array(cik, int).reshape(-1, 4), E, N


def olc(m1, eylem, kesinti):
    r, E, N = istekler(m1, eylem, kesinti)
    ilk = np.full((E, N), -1)
    for e, t, i, _ in r[::-1]:
        ilk[e, i] = t
    pay = float((r[:, 1] % 3 == 2).mean()) if len(r) else float("nan")
    return {"istek": len(r) / E, "miktar": float(r[:, 3].sum()) / E, "siparis_gununde_varan_pay": pay}, ilk


def dp_kaydi(senaryo):
    import olcum_ortak as O
    import run_campaign as RC

    sp = O.spec()
    cfg = RC.scenario_config(sp, next(s for s in sp["scenarios"] if s["key"] == senaryo))
    res, _ = O.dp_rl_coz(cfg)
    fn = O.ortam_politikasi(O.tablo_fn(res.policy), res.spec.ph)
    tohum = [0] if senaryo == "det" else range(700000, 700300)
    ep = [RC._episode_parallel(cfg, fn, s, "local", True) for s in tohum]
    return {k: np.array([np.asarray(e[k]) for e in ep]) for k in ("m1", "acts", "disr")}, float(np.mean([e["cost"] for e in ep]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kampanya", default="data/campaign/g11t")
    ap.add_argument("--senaryo", default="emp")
    ap.add_argument("--out", default="data/reports/g11t/istek_gunu.json")
    a = ap.parse_args()
    kok = pathlib.Path(a.kampanya) / "traj" / a.senaryo
    kayit, maliyet = dp_kaydi(a.senaryo)
    out = {"uretici": "experiments/istek_gunu.py", "senaryo": a.senaryo, "kisitli_dp_maliyet": round(maliyet, 1), "politikalar": {}}
    ilkler = {}
    o, ilkler["kisitli_dp"] = olc(kayit["m1"], kayit["acts"], kayit["disr"])
    out["politikalar"]["kisitli_dp"] = {k: round(v, 4) for k, v in o.items()}
    for p in POLITIKALAR:
        dosya = sorted(kok.glob(f"{p}_s[0-9]*.npz")) or sorted(kok.glob(f"{p}.npz"))
        sat, il = [], []
        for f in dosya:
            z = np.load(f)
            s, i = olc(z["m1"], z["acts"], z["disr"])
            sat.append(s)
            il.append(i)
        r = {k: round(float(np.nanmean([s[k] for s in sat])), 4) for k in sat[0]}
        r["model"] = len(sat)
        pay = [s["siparis_gununde_varan_pay"] for s in sat]
        r["pay_en_dusuk"], r["pay_en_yuksek"] = round(float(np.nanmin(pay)), 4), round(float(np.nanmax(pay)), 4)
        ilkler[p] = np.array(il)
        out["politikalar"][p] = r
    dp, kural = ilkler["kisitli_dp"], ilkler["B5_esik_ikame"][0]
    for p in POLITIKALAR:
        x = ilkler[p]
        out["politikalar"][p]["ilk_istek_dp_ile_ayni_gun"] = round(float((x == dp).mean()), 4)
        out["politikalar"][p]["ilk_istek_kuraldan_bir_gun_gec"] = round(float((x == kural + 1).mean()), 4)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
