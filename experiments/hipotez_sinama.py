"""Firmaya özgü eşiklerin karşılıksız kalan isteklere etkisini ölçer.
Ayrıca 14 ve 28 günlük uyum sürelerinin koşulsuz ikamenin maliyet kalemlerini nasıl değiştirdiğini inceler."""

from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "src"), str(KOK / "experiments"), str(KOK)]
RAPOR = KOK / "data" / "reports" / "g11t"


def bos(sc: str) -> dict:
    import isn_ripple.baselines.dp_joint as J
    import sinirli_kapasite as M
    from isn_ripple.baselines.dp_rl_space import SUBSTITUTE
    bekle = next(a for a in range(5) if a != SUBSTITUTE)
    spec, cfg = M._spec_cfg(sc)
    seeds = list(spec["eval_seeds"])
    res = J.solve_dp_rl_joint(cfg)
    kayit = json.loads((RAPOR / "firma_esik.json").read_text(encoding="utf-8"))["senaryolar"][sc]
    out = {}
    for ad in ("simetrik", "firmaya_ozgu"):
        ks = kayit[ad]
        J._lookup_action = lambda r, t, b, firms, ks=ks: tuple(
            SUBSTITUTE if m1 + p <= k else bekle for (m1, p, _s, _c), k in zip(firms, ks))
        o = M._anatomi_ozet(M._anatomi_sur(res, cfg, seeds), len(seeds), res.budget)
        out[ad] = {"esik": ks, "maliyet": round(o["maliyet_ort"], 2), "kayit": kayit[ad + "_ort"],
                   "istek": round(sum(o["istek_sayisi_firma_bolum_basina"]), 2),
                   "bos_pay": round(o["varis_turu_payi"]["sifir"], 4), "teslim": round(o["teslim_bolum_basina"], 2)}
        assert abs(out[ad]["maliyet"] - out[ad]["kayit"]) < 0.02, out
    return {"senaryo": sc, **out}


def kalem(sc: str) -> dict:
    import sinirli_kapasite as M
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    spec, cfg = M._spec_cfg(sc)
    seeds = list(spec["eval_seeds"])
    top = np.zeros(5)
    for s in seeds:
        env = IsnParallelEnv(cfg, info_sharing="local", seed=s, collab_manual=True)
        env.reset(seed=s)
        k = np.zeros(5)
        while env.agents:
            ac = env.code_for("substitute" if env.can_act() else "wait")
            on_l, on_s = env._prev_lost, env._prev_sub
            _o, r, _t, _u, _i = env.step({a: ac for a in env.agents})
            top_gun = -float(next(iter(r.values())))
            inv = sum(f.m1_inventory + f.p_inventory for f in env.network.factories) * env.cost_hold * env.step_days
            kayip = (env._prev_lost - on_l) * env.cost_lost
            ikame = (env._prev_sub - on_s) * env.cost_sub
            k += [top_gun, inv, kayip, ikame, top_gun - inv - kayip - ikame]
        top += k
    return {"senaryo": sc, **dict(zip(("toplam", "tasima", "kayip", "ikame_bedeli", "yasayabilirlik"),
                                      [round(float(x), 2) for x in top / len(seeds)]))}


if __name__ == "__main__":
    is_ = sys.argv[1]
    fn, sen = {"bos": (bos, ["hard1", "hard2", "hard3"]), "kalem": (kalem, ["emp", "tta14", "tta28"])}[is_]
    with mp.get_context("spawn").Pool(3) as h:
        r = h.map(fn, sen, chunksize=1)
    ad = {"bos": "firma_esik_bos_istek.json", "kalem": "kosulsuz_uyum_kalemleri.json"}[is_]
    (RAPOR / ad).write_text(json.dumps({"uretici": "experiments/hipotez_sinama.py", "sonuc": r}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
