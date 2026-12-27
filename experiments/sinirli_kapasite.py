"""Ortak ikame kapasitesi sınırlıyken firmaların isteklerini ve maliyetlerini inceler.
İstek anında gözlenen kapasiteyi teslimattan hemen önce kalan kapasiteyle karşılaştırır.
İstek ve teslim miktarına konan sınırların etkisini ise kapasite kısıtı olmadan ölçer."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(os.environ.get("ISN_REPO") or pathlib.Path(__file__).resolve().parents[1])
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
sys.stdout.reconfigure(encoding="utf-8")

K_GRID = list(range(7))          # Toplam stok 6 birimi aşmadığında 6 eşiği koşulsuz ikameyle aynı kararı verir.
SPEC_YOLU = os.environ.get("M5_SPEC") or str(ROOT / "configs" / "campaign" / "g10.yaml")


def _spec_cfg(scen: str):
    import run_campaign as RC
    spec = RC.load_spec(SPEC_YOLU)
    cfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == scen))
    return spec, cfg


def bolum(cfg: dict, fn, seed: int) -> dict:
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, info_sharing="local", seed=seed, collab_manual=True)
    obs, _ = env.reset(seed=seed)
    cost, done = 0.0, False
    while not done:
        a = fn(obs, env)
        obs, rew, terms, _tr, _info = env.step(a)
        cost += -float(next(iter(rew.values())))
        done = (not env.agents) or all(terms.values())
    col = env.network.collaboration
    return {"cost": cost, "ikame": float(col.substitute_units), "istek": float(col.substitute_events),
            "kayip": float(env.metrics.lost_penalty_count),
            "df": float(env.metrics.summary()["demand_fulfillment"])}


def esik3(ks):
    """Her firma için malzeme ve ürün stokları toplamını o firmanın eşiğiyle karşılaştıran kuralı oluşturur."""
    def fn(obs, env):
        acts = {a: env.code_for("wait") for a in env.agents}
        if not env.can_act():
            return acts
        for i, f in enumerate(env.network.factories):
            if f.m1_inventory + f.p_inventory <= ks[i]:
                acts[env.agents[i]] = env.code_for("substitute")
        return acts
    return fn


def _ort(rows, anahtar="cost"):
    return float(np.mean([r[anahtar] for r in rows]))


def _esli(a, b):
    """Eşli farkların ortalamasını ve standart hatasını hesaplar."""
    d = np.asarray(a) - np.asarray(b)
    return {"fark": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}


def _esik_isi(arg):
    scen, parca, tun = arg
    _, cfg = _spec_cfg(scen)
    return [(ks, [bolum(cfg, esik3(ks), s)["cost"] for s in tun]) for ks in parca]


def cmd_esik(a) -> None:
    import run_campaign as RC
    from isn_ripple.eval.crn_runner import greedy_substitute_policy, noop_policy
    spec, cfg = _spec_cfg(a.scen)
    tun = list(spec["tuning_seeds"])[: (10 if a.hizli else None)]
    seeds = list(spec["eval_seeds"])[: (30 if a.hizli else None)]
    grid = list(itertools.product(K_GRID, repeat=3))
    parcalar = [grid[i::a.isci * 4] for i in range(a.isci * 4)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.isci) as havuz:
        ham = havuz.map(_esik_isi, [(a.scen, p, tun) for p in parcalar], chunksize=1)
    tablo = {ks: np.array(cs) for parca in ham for ks, cs in parca}
    ort = {ks: float(c.mean()) for ks, c in tablo.items()}
    en_iyi = min(grid, key=lambda ks: ort[ks])                       # Eşitlikte ilk aday seçilir.
    sim = min([(k, k, k) for k in K_GRID], key=lambda ks: ort[ks])
    iki = min([ks for ks in grid if len(set(ks)) <= 2], key=lambda ks: ort[ks])
    sirali = sorted(grid, key=lambda ks: ort[ks])
    k_rc, _ = RC._tune_esik(cfg, "ikame", tun)
    out = {"scen": a.scen, "n_ayar": len(tun), "n_deg": len(seeds), "sure_s": time.perf_counter() - t0,
           "ayar": {"en_iyi": list(en_iyi), "en_iyi_ort": ort[en_iyi],
                    "simetrik": list(sim), "simetrik_ort": ort[sim], "simetrik_run_campaign_k": str(k_rc),
                    "iki_ozdes": list(iki), "iki_ozdes_ort": ort[iki],
                    "ayar_esli_en_iyi_eksi_simetrik": _esli(tablo[en_iyi], tablo[sim]),
                    "ilk10": [{"k": list(ks), "ort": ort[ks]} for ks in sirali[:10]],
                    "simetrik_tablo": {str(k): ort[(k, k, k)] for k in K_GRID},
                    "tum_tablo": {"-".join(map(str, ks)): ort[ks] for ks in grid}}}
    deg = {}
    for ad, fn in (("firmaya_ozgu", esik3(en_iyi)), ("simetrik", esik3(sim)), ("iki_ozdes", esik3(iki)),
                   ("B2", greedy_substitute_policy), ("B0", noop_policy)):
        rows = [bolum(cfg, fn, s) for s in seeds]
        deg[ad] = {"cost": _ort(rows), "ikame": _ort(rows, "ikame"), "kayip": _ort(rows, "kayip"),
                   "df": _ort(rows, "df"), "maliyetler": [r["cost"] for r in rows]}
    from isn_ripple.baselines.dp_joint import drive_env_joint, solve_dp_rl_joint, substitute_budget
    if not a.dp_yok:
        if substitute_budget(cfg) is None:
            from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space
            res = solve_dp_rl_space(cfg)
            es = [drive_env(res, cfg, seed=s) for s in seeds]
        else:
            res = solve_dp_rl_joint(cfg)
            es = [drive_env_joint(res, cfg, seed=s) for s in seeds]
        deg["dp_rl"] = {"cost": float(np.mean([e["total_cost"] for e in es])), "beklenen": float(res.total),
                        "ikame": float(np.mean([e["substitute_units"] for e in es])),
                        "maliyetler": [float(e["total_cost"]) for e in es]}
        b2, dp = deg["B2"]["cost"], deg["dp_rl"]["cost"]
        out["kapanan_pay"] = {ad: (b2 - deg[ad]["cost"]) / (b2 - dp) for ad in ("firmaya_ozgu", "simetrik", "iki_ozdes")}
    out["deg"] = deg
    out["deg_esli_firmaya_ozgu_eksi_simetrik"] = _esli(deg["firmaya_ozgu"]["maliyetler"], deg["simetrik"]["maliyetler"])
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"esik_{a.scen}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(a.scen, "ayarda ilk 5 eşik birleşimi:", out["ayar"]["ilk10"][:5], "simetrik:", out["ayar"]["simetrik_tablo"])
    print({ad: round(v["cost"], 1) for ad, v in deg.items()}, out.get("kapanan_pay"),
          out["deg_esli_firmaya_ozgu_eksi_simetrik"], out["ayar"]["ayar_esli_en_iyi_eksi_simetrik"])


def _bagimlilik_tablolari(res):
    """Aynı gün, kalan kapasite ve firma durumunda kararın diğer firmalara göre değişip değişmediğini inceler.
    `karisik` dizisinin son ekseni sırasıyla tüm değişimleri, stoka bağlı değişimleri ve yoldaki miktara bağlı değişimleri gösterir."""
    from isn_ripple.baselines.dp_joint import _decode
    from isn_ripple.baselines.dp_rl_space import SUBSTITUTE, _apply_action
    spec, n = res.spec, res.n_firms
    out = {}
    for t, d in enumerate(res._days):
        if len(d["combos"]) <= 1:
            continue
        N = res._sizes[t]
        st = res._states[t]
        feas1 = np.array([_apply_action(spec, t, m1, col, SUBSTITUTE) != tuple(col) + (0,)
                          for (m1, p, sup, col) in st])
        stok_id = np.array([m1 * 64 + p for (m1, p, sup, col) in st])
        boru = {}
        boru_id = np.array([boru.setdefault((sup, col), len(boru)) for (m1, p, sup, col) in st])
        keys = d["keys"]
        b_i, idxs = _decode(keys, [N] * n)
        combos = np.array(d["combos"])
        acts = combos[d["act"].astype(int)]
        feas = np.stack([feas1[idxs[k]] for k in range(n)], axis=1)
        karisik = np.zeros((len(keys), n, 3), dtype=bool)
        for k in range(n):
            o = [j for j in range(n) if j != k]
            temel = [b_i, idxs[k]]
            gruplar = (temel,
                       temel + [boru_id[idxs[o[0]]], boru_id[idxs[o[1]]]],
                       temel + [stok_id[idxs[o[0]]], stok_id[idxs[o[1]]]])
            for gi, sut in enumerate(gruplar):
                _, inv = np.unique(np.stack(sut, axis=1), axis=0, return_inverse=True)
                inv = inv.reshape(-1)
                ng = inv.max() + 1
                mn = np.full(ng, 9, dtype=np.int8)
                mx = np.full(ng, -1, dtype=np.int8)
                np.minimum.at(mn, inv, acts[:, k])
                np.maximum.at(mx, inv, acts[:, k])
                karisik[:, k, gi] = (mn != mx)[inv]
        out[t] = {"keys": keys, "feas": feas, "karisik": karisik, "acts": acts}
    return out


def _anatomi_sur(res, cfg, seeds, *, fixed_action=None, bag=None) -> dict:
    """Politikayı veya sabit eylemi modelde uygulayarak istek ve teslimatları sayar."""
    from isn_ripple.baselines.b3_oracle_env import demand_stream
    from isn_ripple.baselines.dp_joint import _encode1, _joint_day, _lookup_action
    from isn_ripple.baselines.dp_rl_space import SUBSTITUTE, _apply_action
    spec, ph = res.spec, res.spec.ph
    n, period, cap = res.n_firms, res.period, res.budget
    L = ph.lt_ff
    order = set(ph.order_days)
    S: dict = {
        "maliyetler": [], "karar_gunu": 0,
        "uygun_firma_karar": 0, "uygun_ikame": 0,
        "cift_ozdes_uygun": 0, "cift_farkli_eylem": 0, "farklida_ikame_isteyen_sira": [0, 0, 0],
        "gun_en_az_iki_uygun": 0, "gun_karisik_eylem": 0,
        "bag_n": 0, "bag_herhangi": 0, "bag_stok": 0, "bag_yoldaki": 0,
        "bag_n_ikame": 0, "bag_herhangi_ikame": 0,
        "teslim_firma": [0.0] * n, "istek_firma": [0.0] * n, "istek_sayisi_firma": [0] * n,
        "varis": {"tam": 0, "kismi": 0, "sifir": 0},
        "teslim_periyot_gunu": [0.0, 0.0, 0.0], "istek_periyot_gunu": [0.0, 0.0, 0.0],
        "istek_gunu_faz": [0, 0, 0], "istek_miktari": {},
        "periyot_kullanim": {}, "varis_basi_butce": {},
        "gozlem_n": 0, "gozlem_farkli": 0, "gozlem_yeter_dedi_eksik_geldi": 0, "gozlem_yetmez_dedi_tam_geldi": 0,
        "gozlem_esit_ama_baska_periyot": 0, "gozlem_ayni_periyot": 0,
        "istek_ani_stok": {}, "ilk_istek_gunu": [],
    }
    for s in seeds:
        dem = demand_stream(cfg, s)
        firms = tuple((ph.init, ph.init, (0, 0), tuple([0] * L)) for _ in range(n))
        b = cap
        total = 0.0
        b_gun_basi = {}                    # Gözlem, günün olaylarından önce kalan kapasiteyi gösterir.
        acik = []
        kull = {}
        ilk = [None] * n
        for t in range(ph.T):
            b_gun_basi[t] = b
            if fixed_action is not None:
                acts = tuple([fixed_action] * n)
            else:
                acts = _lookup_action(res, t, b, firms)
            ext = []
            uyg = []
            for i, ((m1, p, sup, col), ac) in enumerate(zip(firms, acts)):
                e_sub = _apply_action(spec, t, m1, col, SUBSTITUTE)
                uygun = e_sub != tuple(col) + (0,)
                uyg.append(uygun)
                e = _apply_action(spec, t, m1, col, ac)
                if ac == SUBSTITUTE and uygun:
                    q_ist = e[L]
                    acik.append((i, t, q_ist, b))
                    S["istek_gunu_faz"][t % period] += 1
                    S["istek_miktari"][q_ist] = S["istek_miktari"].get(q_ist, 0) + 1
                    S["istek_ani_stok"][m1 + p] = S["istek_ani_stok"].get(m1 + p, 0) + 1
                    S["istek_sayisi_firma"][i] += 1
                    if ilk[i] is None:
                        ilk[i] = t
                ext.append((m1, p, sup, e))
            if spec.rl_can_act(t):
                S["karar_gunu"] += 1
                S["uygun_firma_karar"] += sum(uyg)
                S["uygun_ikame"] += sum(1 for i in range(n) if uyg[i] and acts[i] == SUBSTITUTE)
                if sum(uyg) >= 2:
                    S["gun_en_az_iki_uygun"] += 1
                    if len({acts[i] for i in range(n) if uyg[i]}) > 1:
                        S["gun_karisik_eylem"] += 1
                for i, j in itertools.combinations(range(n), 2):
                    if uyg[i] and uyg[j] and firms[i] == firms[j]:
                        S["cift_ozdes_uygun"] += 1
                        if acts[i] != acts[j]:
                            S["cift_farkli_eylem"] += 1
                            S["farklida_ikame_isteyen_sira"][i if acts[i] == SUBSTITUTE else j] += 1
                if bag is not None and t in bag and any(uyg):
                    idxs = [res._index[t][f] for f in firms]
                    key = _encode1(0 if cap is None else int(b), idxs, res._sizes[t])
                    pos = int(np.searchsorted(bag[t]["keys"], key))
                    if pos < len(bag[t]["keys"]) and bag[t]["keys"][pos] == key:
                        for i in range(n):
                            if uyg[i]:
                                kz = bag[t]["karisik"][pos, i]
                                S["bag_n"] += 1
                                S["bag_herhangi"] += int(kz[0])
                                S["bag_stok"] += int(kz[1])
                                S["bag_yoldaki"] += int(kz[2])
                                if acts[i] == SUBSTITUTE:
                                    S["bag_n_ikame"] += 1
                                    S["bag_herhangi_ikame"] += int(kz[0])
            qs = tuple(int(dem.get((i, t), 0)) if t in order else 0 for i in range(n))
            istekler = [f[3][0] for f in ext]
            firms, b, c, _sh, deliv = _joint_day(spec, t, tuple(ext), b, qs, period, cap)
            total += c
            per = (t - 1) // period                 # Dönemin son gününde gelen malzeme o dönemin kapasitesinden düşülür.
            pg = (t - 1) % period
            if any(q > 0 for q in istekler):
                S["varis_basi_butce"][str(b_gun_basi[t])] = S["varis_basi_butce"].get(str(b_gun_basi[t]), 0) + 1
            for i in range(n):
                if istekler[i] > 0:
                    S["teslim_firma"][i] += deliv[i]
                    S["istek_firma"][i] += istekler[i]
                    S["teslim_periyot_gunu"][pg] += deliv[i]
                    S["istek_periyot_gunu"][pg] += istekler[i]
                    kull[per] = kull.get(per, 0) + deliv[i]
                    tur = "tam" if deliv[i] == istekler[i] else ("sifir" if deliv[i] == 0 else "kismi")
                    S["varis"][tur] += 1
                    kayit = next(k for k in acik if k[0] == i and k[1] == t - L)
                    acik.remove(kayit)
                    if cap is not None:
                        b_goz, b_var = kayit[3], b_gun_basi[t]
                        S["gozlem_n"] += 1
                        S["gozlem_farkli"] += int(b_goz != b_var)
                        ayni_per = ((t - L) - 1) // period == per
                        S["gozlem_ayni_periyot"] += int(ayni_per)
                        S["gozlem_esit_ama_baska_periyot"] += int(b_goz == b_var and not ayni_per)
                        S["gozlem_yeter_dedi_eksik_geldi"] += int(b_goz >= istekler[i] and deliv[i] < istekler[i])
                        S["gozlem_yetmez_dedi_tam_geldi"] += int(b_goz < istekler[i] and deliv[i] == istekler[i])
        ilk_per = (ph.d_start + 1 + L - 1) // period
        son_per = (min(ph.d_start + ph.d_dur + L, ph.T - 1) - 1) // period
        for per in range(ilk_per, son_per + 1):
            u = int(kull.get(per, 0))
            S["periyot_kullanim"][u] = S["periyot_kullanim"].get(u, 0) + 1
        S["maliyetler"].append(round(total, 1))
        S["ilk_istek_gunu"].append(ilk)
    return S


def _anatomi_ozet(S: dict, n_bolum: int, cap) -> dict:
    def oran(a, b):
        return None if b == 0 else a / b
    top_teslim = sum(S["teslim_firma"])
    pk = S["periyot_kullanim"]
    npk = sum(pk.values())
    ilk = np.array([[np.nan if x is None else x for x in r] for r in S["ilk_istek_gunu"]], dtype=float)
    return {
        "maliyet_ort": float(np.mean(S["maliyetler"])),
        "karar_gunu_bolum_basina": S["karar_gunu"] / n_bolum,
        "uygun_firma_karar_bolum_basina": S["uygun_firma_karar"] / n_bolum,
        "uygunken_ikame_orani": oran(S["uygun_ikame"], S["uygun_firma_karar"]),
        "ayni_yerel_durum_cift_sayisi_bolum_basina": S["cift_ozdes_uygun"] / n_bolum,
        "ayni_yerel_durumda_farkli_eylem_orani": oran(S["cift_farkli_eylem"], S["cift_ozdes_uygun"]),
        "farkli_eylemde_ikame_isteyen_firma_sirasi": S["farklida_ikame_isteyen_sira"],
        "en_az_iki_uygun_firma_gun_bolum_basina": S["gun_en_az_iki_uygun"] / n_bolum,
        "o_gunlerde_karisik_eylem_orani": oran(S["gun_karisik_eylem"], S["gun_en_az_iki_uygun"]),
        "karar_otekilere_bagli_pay": oran(S["bag_herhangi"], S["bag_n"]),
        "karar_otekilerin_stokuna_bagli_pay": oran(S["bag_stok"], S["bag_n"]),
        "karar_otekilerin_yoldaki_birimine_bagli_pay": oran(S["bag_yoldaki"], S["bag_n"]),
        "ikame_kararlarinda_otekilere_bagli_pay": oran(S["bag_herhangi_ikame"], S["bag_n_ikame"]),
        "bagimlilik_olculen_karar": S["bag_n"],
        "teslim_bolum_basina": top_teslim / n_bolum,
        "teslim_firma_bolum_basina": [x / n_bolum for x in S["teslim_firma"]],
        "teslim_firma_payi": [oran(x, top_teslim) for x in S["teslim_firma"]],
        "istek_firma_bolum_basina": [x / n_bolum for x in S["istek_firma"]],
        "istek_sayisi_firma_bolum_basina": [x / n_bolum for x in S["istek_sayisi_firma"]],
        "karsilanma_orani_firma": [oran(a, b) for a, b in zip(S["teslim_firma"], S["istek_firma"])],
        "istek_basina_teslim": oran(top_teslim, sum(S["varis"].values())),
        "istek_basina_istenen": oran(sum(S["istek_firma"]), sum(S["varis"].values())),
        "varis_turu_payi": {k: oran(v, sum(S["varis"].values())) for k, v in S["varis"].items()},
        "teslim_periyot_gunu_payi": [oran(x, top_teslim) for x in S["teslim_periyot_gunu"]],
        "istek_varis_periyot_gunu_payi": [oran(x, sum(S["istek_periyot_gunu"])) for x in S["istek_periyot_gunu"]],
        "istek_acilis_gunu_faz_payi": [oran(x, sum(S["istek_gunu_faz"])) for x in S["istek_gunu_faz"]],
        "istek_miktari_dagilimi": {str(k): v / sum(S["istek_miktari"].values())
                                   for k, v in sorted(S["istek_miktari"].items())},
        "istek_ani_stok_dagilimi": {str(k): v / sum(S["istek_ani_stok"].values())
                                    for k, v in sorted(S["istek_ani_stok"].items())},
        "periyot_kullanim_dagilimi": {str(k): v / npk for k, v in sorted(pk.items())},
        "periyot_kullanim_ort": sum(k * v for k, v in pk.items()) / npk,
        "butce_tam_kullanilan_periyot_payi": None if cap is None else pk.get(int(cap), 0) / npk,
        "ilk_istek_gunu_firma_ort": [float(x) for x in np.nanmean(ilk, axis=0)],
        "gozlem": {"n": S["gozlem_n"],
                   "gozlenen_ile_varis_gunu_butcesi_farkli": oran(S["gozlem_farkli"], S["gozlem_n"]),
                   "istek_ve_varis_ayni_periyotta": oran(S["gozlem_ayni_periyot"], S["gozlem_n"]),
                   "sayi_esit_ama_baska_periyot": oran(S["gozlem_esit_ama_baska_periyot"], S["gozlem_n"]),
                   "gozlem_yeter_dedi_eksik_geldi": oran(S["gozlem_yeter_dedi_eksik_geldi"], S["gozlem_n"]),
                   "gozlem_yetmez_dedi_tam_geldi": oran(S["gozlem_yetmez_dedi_tam_geldi"], S["gozlem_n"])},
    }


def cmd_anatomi(a) -> None:
    from isn_ripple.baselines.dp_joint import drive_env_joint, solve_dp_rl_joint
    from isn_ripple.baselines.dp_rl_space import SUBSTITUTE
    spec, cfg = _spec_cfg(a.scen)
    seeds = list(spec["eval_seeds"])[: (30 if a.hizli else None)]
    t0 = time.perf_counter()
    res = solve_dp_rl_joint(cfg)
    t_coz = time.perf_counter() - t0
    bag = _bagimlilik_tablolari(res)
    # Her durum grubunun ağırlığı aynıdır.
    n_kar, n_top = 0, 0
    for t, d in bag.items():
        m = d["feas"]
        n_top += int(m.sum())
        n_kar += int((d["karisik"][:, :, 0] & m).sum())
    S = _anatomi_sur(res, cfg, seeds, bag=bag)
    oz = _anatomi_ozet(S, len(seeds), res.budget)
    oz["erisilebilir_ortak_durumlarda_otekilere_bagli_pay"] = n_kar / max(1, n_top)
    es = [drive_env_joint(res, cfg, seed=s) for s in seeds]
    oz["saglama"] = {"ortam_maliyet_ort": float(np.mean([e["total_cost"] for e in es])),
                     "model_maliyet_ort": oz["maliyet_ort"],
                     "bolum_bazinda_en_buyuk_fark": float(np.max(np.abs(np.array([e["total_cost"] for e in es])
                                                                       - np.array(S["maliyetler"])))),
                     "durum_uyumsuzlugu": int(sum(len(e["state_mismatches"]) for e in es)),
                     "beklenen": float(res.total), "cozum_s": t_coz}
    Sg = _anatomi_sur(res, cfg, seeds, fixed_action=SUBSTITUTE)
    og = _anatomi_ozet(Sg, len(seeds), res.budget)
    eg = [drive_env_joint(res, cfg, seed=s, fixed_action=SUBSTITUTE) for s in seeds]
    og["saglama"] = {"ortam_maliyet_ort": float(np.mean([e["total_cost"] for e in eg])),
                     "model_maliyet_ort": og["maliyet_ort"],
                     "durum_uyumsuzlugu": int(sum(len(e["state_mismatches"]) for e in eg))}
    out = {"scen": a.scen, "butce": res.budget, "n_deg": len(seeds), "dp_rl_ortak": oz, "acgozlu": og}
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"anatomi_{a.scen}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def miktar_politikasi(k, c, varyant: str):
    """Stok eşiğine göre ikame isteyen ve miktarı sınırlayan bir politika oluşturur.
    `istek` seçeneğinde yalnızca sınırlı miktar yolda sayılır. `teslim` seçeneğinde ihtiyacın tamamı varışa kadar yolda sayılır."""
    def fn(obs, env):
        acts = {a: env.code_for("wait") for a in env.agents}
        if not env.can_act():
            return acts
        col = env.network.collaboration
        for i, f in enumerate(env.network.factories):
            if f.m1_inventory + f.p_inventory > k:
                continue
            if c is None:
                acts[env.agents[i]] = env.code_for("substitute")
                continue
            poz = f.m1_inventory + f.pending_collab
            if poz > f.s:
                continue
            ihtiyac = f.S - poz
            gonder = min(int(c), ihtiyac)
            if varyant == "istek":
                f.pending_collab += gonder
                env.env.process(col._fulfill_manual(f.factory_id, gonder, "substitute"))
            else:
                f.pending_collab += ihtiyac
                env.env.process(col._fulfill_manual(f.factory_id, gonder, "substitute"))
                if ihtiyac > gonder:
                    def kapat(f=f, artik=ihtiyac - gonder):
                        yield env.env.timeout(col.lt_ff)
                        f.pending_collab -= artik
                    env.env.process(kapat())
        return acts
    return fn


def _miktar_isi(arg):
    scen, varyant, c, tun, seeds = arg
    _, cfg = _spec_cfg(scen)
    tab = {k: float(np.mean([bolum(cfg, miktar_politikasi(k, c, varyant), s)["cost"] for s in tun])) for k in K_GRID}
    kbest = min(K_GRID, key=lambda k: tab[k])
    r = {}
    for ad, k in (("acgozlu", 6), ("esikli", kbest)):
        rows = [bolum(cfg, miktar_politikasi(k, c, varyant), s) for s in seeds]
        r[ad] = {"k": k, "cost": _ort(rows), "ikame": _ort(rows, "ikame"), "istek": _ort(rows, "istek"),
                 "kayip": _ort(rows, "kayip"), "df": _ort(rows, "df"),
                 "istek_basina_teslim": _ort(rows, "ikame") / max(1e-9, _ort(rows, "istek")),
                 "maliyetler": [x["cost"] for x in rows]}
    r["ayar_tablo"] = {str(k): v for k, v in tab.items()}
    return scen, varyant, c, r


def cmd_miktar(a) -> None:
    spec, _ = _spec_cfg("emp")
    tun = list(spec["tuning_seeds"])[: (10 if a.hizli else None)]
    seeds = list(spec["eval_seeds"])[: (30 if a.hizli else None)]
    isler = [("emp", "istek", None, tun, seeds)]
    isler += [("emp", v, c, tun, seeds) for v in ("istek", "teslim") for c in (1, 2, 3, 4)]
    with mp.get_context("spawn").Pool(a.isci) as havuz:
        ham = havuz.map(_miktar_isi, isler, chunksize=1)
    out = {"n_ayar": len(tun), "n_deg": len(seeds), "sonuc": {}}
    for scen, v, c, r in ham:
        out["sonuc"][f"{v}_c{'sinirsiz' if c is None else c}"] = r
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "miktar_emp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for ad, r in out["sonuc"].items():
        print(ad, {q: (r[q]["k"], round(r[q]["cost"], 1), round(r[q]["ikame"], 1), round(r[q]["istek"], 1),
                       round(r[q]["kayip"], 2)) for q in ("acgozlu", "esikli")})


def cmd_butce_gozlem(a) -> None:
    from isn_ripple.eval.crn_runner import greedy_substitute_policy
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    spec, cfg = _spec_cfg(a.scen)
    seeds = list(spec["eval_seeds"])[: (30 if a.hizli else None)]
    n = farkli = ayni_per = obs_ayni = 0
    per = int(cfg["talep"]["demand_period_days"])
    for s in seeds:
        env = IsnParallelEnv(cfg, info_sharing="local", seed=s, collab_manual=True)
        obs, _ = env.reset(seed=s)
        col = env.network.collaboration
        acilis = {}
        varis = []

        def kanca(ev, col=col, varis=varis):
            if ev["mechanism"] == "substitute":
                varis.append((int(ev["to"]), int(ev["day"]), float(col.sub_remaining) + float(ev["substitute_qty"]),
                              float(ev["requested"]), float(ev["substitute_qty"])))
        col.on_transfer = kanca
        done = False
        while not done:
            t = env.t
            onceki = [f.pending_collab for f in env.network.factories]
            b_goz = float(col.sub_remaining)
            b_obs = [float(obs[ag][-1]) for ag in env.agents]
            acts = greedy_substitute_policy(obs, env)
            ajanlar = list(env.agents)
            # Teslim süresi bir adımdan uzun olduğu için yeni istekler yoldaki teslimatlardan belirlenebilir.
            once_tr = {i: len(col.in_transit.get(i, [])) for i in range(len(ajanlar))}
            obs, rew, terms, _tr, _info = env.step(acts)
            for i in range(len(ajanlar)):
                for e in col.in_transit.get(i, []):
                    if int(e[0]) == t + col.lt_ff:
                        acilis[(i, t + col.lt_ff)] = (t, b_goz, b_obs[i])
            done = (not env.agents) or all(terms.values())
        for (i, gun, b_var, ist, tes) in varis:
            if (i, gun) not in acilis:
                continue
            t_ac, b_goz, b_obs = acilis[(i, gun)]
            n += 1
            farkli += int(b_goz != b_var)
            ayni_per += int((t_ac - 1) // per == (gun - 1) // per)
            obs_ayni += int(b_obs == b_goz)
    out = {"scen": a.scen, "politika": "acgozlu ikame", "istek_sayisi": n,
           "gozlenen_ile_teslim_oncesi_butce_farkli": farkli / max(1, n),
           "istek_ve_varis_ayni_periyotta": ayni_per / max(1, n),
           "gozlem_vektoru_son_bileseni_sub_remaining_ile_ayni": obs_ayni / max(1, n)}
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"butce_gozlem_{a.scen}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


def cmd_bilesen(a) -> None:
    """Koşulsuz ikamenin maliyet kalemlerini farklı kapasite düzeylerinde hesaplar."""
    from isn_ripple.eval.crn_runner import greedy_substitute_policy
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    out = {}
    for scen in ("emp", "hard3", "hard2", "hard1"):
        spec, cfg = _spec_cfg(scen)
        seeds = list(spec["eval_seeds"])[: (30 if a.hizli else None)]
        h = float(cfg["maliyet"]["cost_holding_per_unit_day"])
        p = float(cfg["maliyet"]["cost_lost_sale_per_unit"])
        g = float(cfg["maliyet"]["cost_substitute_premium"])
        lam = float(cfg["odul"]["viability_weight"])
        acc = {"cost": [], "stok_tutma": [], "kayip_satis": [], "ikame_primi": [], "yasayabilirlik": [],
               "ikame": [], "istek": []}
        for s in seeds:
            env = IsnParallelEnv(cfg, info_sharing="local", seed=s, collab_manual=True)
            obs, _ = env.reset(seed=s)
            facs = env.network.factories
            cost = stok = ac = 0.0
            done = False
            while not done:
                obs, rew, terms, _tr, _i = env.step(greedy_substitute_policy(obs, env))
                cost += -float(next(iter(rew.values())))
                stok += sum(f.m1_inventory + f.p_inventory for f in facs) * env.step_days
                ac += sum(1 for f in facs if f.m1_inventory == 0 and f.p_inventory == 0) * env.step_days
                done = (not env.agents) or all(terms.values())
            col = env.network.collaboration
            acc["cost"].append(cost)
            acc["stok_tutma"].append(h * stok)
            acc["kayip_satis"].append(p * env.metrics.lost_penalty_count)
            acc["ikame_primi"].append(g * col.substitute_units)
            acc["yasayabilirlik"].append(lam * ac)
            acc["ikame"].append(col.substitute_units)
            acc["istek"].append(col.substitute_events)
        out[scen] = {k: float(np.mean(v)) for k, v in acc.items()}
    od = pathlib.Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "bilesen_acgozlu.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def _s(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def _y(x):
    return "–" if x is None else f"%{100 * x:.1f}".replace(".", ",")


def cmd_rapor(a) -> None:
    od = pathlib.Path(a.out)

    def oku(ad):
        p = od / ad
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    L = ["# Sınırlı ikame kapasitesinde eğitim gerektirmeyen politikalar", "", "Raporu oluşturan program `sinirli_kapasite.py`. Tablo değerlendirmede kullanılan "
         "talep gerçekleşmeleri (0-299) için ortalama maliyetleri gösterir. Eşikler ayrı bir talep örnekleminde seçilir.", "",
         "## Firmaya özgü eşikler", "",
         "| Senaryo | Müdahalesiz politika | Koşulsuz ikame | Simetrik eşik (k) | İki firma özdeş (k1,k2,k3) | Firmaya özgü (k1,k2,k3) | "
         "Ortak kısıtlı DP | Firmaya özgü − simetrik (eşli, ± SH) | Kapanan pay: simetrik | firmaya özgü |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in ("hard1", "hard2", "hard3", "emp"):
        r = oku(f"esik_{sc}.json")
        if r is None:
            continue
        d, ay = r["deg"], r["ayar"]
        e = r["deg_esli_firmaya_ozgu_eksi_simetrik"]
        kp = r.get("kapanan_pay", {})
        L.append(f"| {sc} | {_s(d['B0']['cost'])} | {_s(d['B2']['cost'])} | {_s(d['simetrik']['cost'])} "
                 f"({ay['simetrik'][0]}) | {_s(d['iki_ozdes']['cost'])} ({','.join(map(str, ay['iki_ozdes']))}) | "
                 f"{_s(d['firmaya_ozgu']['cost'])} ({','.join(map(str, ay['en_iyi']))}) | "
                 f"{_s(d.get('dp_rl', {}).get('cost'))} | {_s(e['fark'])} ± {_s(e['se'])} | "
                 f"{_y(kp.get('simetrik'))} | {_y(kp.get('firmaya_ozgu'))} |")
    L += ["", "Eşik seçiminde kullanılan talep gerçekleşmelerinin ortalama maliyetleri", "",
          "| Senaryo | En iyi simetrik eşik | Firmaya özgü en iyi eşikler | Fark (eşli, ± SH) | İlk beş birleşim |", "|---|---|---|---|---|"]
    for sc in ("hard1", "hard2", "hard3", "emp"):
        r = oku(f"esik_{sc}.json")
        if r is None:
            continue
        ay = r["ayar"]
        e = ay["ayar_esli_en_iyi_eksi_simetrik"]
        ilk = "; ".join(f"({','.join(map(str, x['k']))}) {_s(x['ort'])}" for x in ay["ilk10"][:5])
        L.append(f"| {sc} | {_s(ay['simetrik_ort'])} | {_s(ay['en_iyi_ort'])} | {_s(e['fark'])} ± {_s(e['se'])} | {ilk} |")
    L += ["", "## Ortak kısıtlı DP politikasının kararları", ""]
    anat = {sc: oku(f"anatomi_{sc}.json") for sc in ("hard1", "hard2", "hard3")}
    anat = {k: v for k, v in anat.items() if v}
    if anat:
        satirlar = [
            ("Maliyet (model = ortam)", lambda o: _s(o["maliyet_ort"])),
            ("Bölüm başına ikame istenebilen firma-gün sayısı", lambda o: _s(o["uygun_firma_karar_bolum_basina"])),
            ("Bu günlerde ikame isteme oranı", lambda o: _y(o["uygunken_ikame_orani"])),
            ("Aynı yerel durumda iki firma (çift-gün), bölüm başına", lambda o: _s(o["ayni_yerel_durum_cift_sayisi_bolum_basina"], 2)),
            ("Bu çiftlerde farklı eylem oranı", lambda o: _y(o["ayni_yerel_durumda_farkli_eylem_orani"])),
            ("Farklı eylemde ikameyi isteyen firma (1., 2., 3.)", lambda o: str(o["farkli_eylemde_ikame_isteyen_firma_sirasi"])),
            ("En az iki firmanın isteyebildiği gün, bölüm başına", lambda o: _s(o["en_az_iki_uygun_firma_gun_bolum_basina"])),
            ("Bu günlerde firmaların farklı eylem seçme oranı", lambda o: _y(o["o_gunlerde_karisik_eylem_orani"])),
            ("Karar öteki firmaların durumuna bağlı (karar anı payı)", lambda o: _y(o["karar_otekilere_bagli_pay"])),
            ("Diğer firmaların stokuna bağlı kararların payı (yoldakiler sabitken)", lambda o: _y(o["karar_otekilerin_stokuna_bagli_pay"])),
            ("Diğer firmaların yoldaki miktarına bağlı kararların payı (stok sabitken)", lambda o: _y(o["karar_otekilerin_yoldaki_birimine_bagli_pay"])),
            ("Erişilebilir durumlar üzerinden (ağırlıksız) bağlı pay", lambda o: _y(o.get("erisilebilir_ortak_durumlarda_otekilere_bagli_pay"))),
            ("Teslim edilen ikame birimi, bölüm başına", lambda o: _s(o["teslim_bolum_basina"])),
            ("Teslimin firmalara dağılımı (1., 2., 3.)", lambda o: " / ".join(_y(x) for x in o["teslim_firma_payi"])),
            ("İsteğin karşılanma oranı (1., 2., 3.)", lambda o: " / ".join(_y(x) for x in o["karsilanma_orani_firma"])),
            ("İstek başına istenen / teslim edilen", lambda o: f"{_s(o['istek_basina_istenen'], 2)} / {_s(o['istek_basina_teslim'], 2)}"),
            ("Varışların tam / kısmi / sıfır payı", lambda o: " / ".join(_y(o["varis_turu_payi"][k]) for k in ("tam", "kismi", "sifir"))),
            ("Teslimatların talep dönemindeki günlere dağılımı (1., 2., 3. gün)", lambda o: " / ".join(_y(x) for x in o["teslim_periyot_gunu_payi"])),
            ("İkame kapasitesinin tamamının kullanıldığı talep dönemlerinin payı", lambda o: _y(o["butce_tam_kullanilan_periyot_payi"])),
            ("Talep dönemi başına kullanılan birim (ortalama)", lambda o: _s(o["periyot_kullanim_ort"], 2)),
            ("İlk istek günü (1., 2., 3. firma)", lambda o: " / ".join(_s(x) for x in o["ilk_istek_gunu_firma_ort"])),
            ("Gözlenen kapasite ile varış gününün başındaki kapasitenin farklı olduğu isteklerin payı", lambda o: _y(o["gozlem"]["gozlenen_ile_varis_gunu_butcesi_farkli"])),
            ("İstek ve varış aynı talep döneminde", lambda o: _y(o["gozlem"]["istek_ve_varis_ayni_periyotta"])),
            ("Gözlenen kapasite yeterliyken eksik teslimat", lambda o: _y(o["gozlem"]["gozlem_yeter_dedi_eksik_geldi"])),
            ("Gözlenen kapasite yetersizken tam teslimat", lambda o: _y(o["gozlem"]["gozlem_yetmez_dedi_tam_geldi"])),
        ]
        bas = "| Ölçü | " + " | ".join(f"{sc} ortak kısıtlı DP | {sc} koşulsuz ikame" for sc in anat) + " |"
        L += [bas, "|---|" + "---|" * (2 * len(anat))]
        for ad, f in satirlar:
            h = []
            for sc, r in anat.items():
                for pol in ("dp_rl_ortak", "acgozlu"):
                    try:
                        h.append(f(r[pol]))
                    except (KeyError, TypeError):
                        h.append("–")
            L.append(f"| {ad} | " + " | ".join(h) + " |")
        L += ["", "Model ile ortamın karşılaştırması: " + "; ".join(
            f"{sc}: ortam {_s(r['dp_rl_ortak']['saglama']['ortam_maliyet_ort'])}, model "
            f"{_s(r['dp_rl_ortak']['saglama']['model_maliyet_ort'])}, bölüm bazında en büyük fark "
            f"{_s(r['dp_rl_ortak']['saglama']['bolum_bazinda_en_buyuk_fark'], 2)}, durum uyumsuzluğu "
            f"{r['dp_rl_ortak']['saglama']['durum_uyumsuzlugu']}" for sc, r in anat.items()) + "."]
    m = oku("miktar_emp.json")
    if m:
        L += ["", "## İstek miktarının etkisi (sınırsız ikame kapasitesi, emp)", "",
              "| Varyant | c | Koşulsuz ikame maliyeti | ikame birimi | istek sayısı | kayıp sipariş | Ertelemeli ikame eşiği k | maliyet | "
              "ikame birimi | kayıp sipariş |", "|---|---|---|---|---|---|---|---|---|---|"]
        for ad, r in m["sonuc"].items():
            v, c = ad.split("_c")
            g, e = r["acgozlu"], r["esikli"]
            L.append(f"| {'İstek miktarı sınırlı' if v == 'istek' else 'Teslim miktarı sınırlı'} | {c} | {_s(g['cost'])} | "
                     f"{_s(g['ikame'])} | {_s(g['istek'])} | {_s(g['kayip'], 2)} | {e['k']} | {_s(e['cost'])} | "
                     f"{_s(e['ikame'])} | {_s(e['kayip'], 2)} |")
    bl = oku("bilesen_acgozlu.json")
    if bl:
        L += ["", "Sınırlı ve sınırsız kapasitede koşulsuz ikamenin maliyet bileşenleri", "",
              "| İkame kapasitesi | Toplam | Stok taşıma | Kayıp satış | İkame primi | Yaşayabilirlik cezası | Teslim edilen birim | İstek |",
              "|---|---|---|---|---|---|---|---|"]
        for sc, ad in (("emp", "sınırsız"), ("hard3", "3"), ("hard2", "2"), ("hard1", "1")):
            r = bl[sc]
            L.append(f"| {ad} | {_s(r['cost'])} | {_s(r['stok_tutma'])} | {_s(r['kayip_satis'])} | "
                     f"{_s(r['ikame_primi'])} | {_s(r['yasayabilirlik'])} | {_s(r['ikame'])} | {_s(r['istek'])} |")
    bg = [oku(f"butce_gozlem_{sc}.json") for sc in ("hard1", "hard2", "hard3")]
    if any(bg):
        L += ["", "## Koşulsuz ikamede ortamda gözlenen ikame kapasitesi", "",
              "| Senaryo | İstek | Gözlenen kapasite ile teslim öncesi kapasitenin farklı olduğu isteklerin payı | İstek ve varış aynı talep döneminde | Gözlem vektörünün son "
              "bileşeni = sub_remaining |", "|---|---|---|---|---|"]
        for r in bg:
            if r:
                L.append(f"| {r['scen']} | {r['istek_sayisi']} | {_y(r['gozlenen_ile_teslim_oncesi_butce_farkli'])} | "
                         f"{_y(r['istek_ve_varis_ayni_periyotta'])} | "
                         f"{_y(r['gozlem_vektoru_son_bileseni_sub_remaining_ile_ayni'])} |")
    L.append("")
    (od / "sinirli_kapasite.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=["esik", "anatomi", "miktar", "butce_gozlem", "bilesen", "rapor"])
    ap.add_argument("--scen", default="hard2")
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--dp-yok", dest="dp_yok", action="store_true", help="esik işleminde ortak kısıtlı DP çözümünü yeniden hesaplama")
    ap.add_argument("--out", default=str(ROOT / "data" / "reports" / "sinirli_kapasite"))
    a = ap.parse_args()
    {"esik": cmd_esik, "anatomi": cmd_anatomi, "miktar": cmd_miktar, "butce_gozlem": cmd_butce_gozlem,
     "bilesen": cmd_bilesen,
     "rapor": cmd_rapor}[a.komut](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
