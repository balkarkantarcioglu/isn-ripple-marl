"""Kısıtlı DP politikalarını çözmek ve aynı siparişlerle simülasyonda sınamak için ortak işlevler sunar."""

from __future__ import annotations

import math
import multiprocessing as mp
import pathlib
import sys
import time

BURASI = pathlib.Path(__file__).resolve().parent


def _kok() -> pathlib.Path:
    """Deney tanımlarını üst klasörde bulamazsa çalışma klasörünü depo kökü olarak kullanır."""
    if (BURASI.parent / "configs" / "campaign").is_dir():
        return BURASI.parent
    return pathlib.Path.cwd()


ROOT = _kok()
for _p in (str(ROOT / "experiments"), str(ROOT / "src"), str(BURASI)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_SPEC = None


def spec(ad: str | None = None):
    """İlk çağrıda deney tanımını yükler ve sonraki çağrılarda aynı tanımı döndürür.
    Ad verilmezse `OLCUM_SPEC` değerini, o da yoksa `g10` deneyini kullanır."""
    import os
    ad = ad or os.environ.get("OLCUM_SPEC", "g10")
    global _SPEC
    if _SPEC is None:
        import run_campaign as RC
        _SPEC = RC.load_spec(str(ROOT / "configs" / "campaign" / f"{ad}.yaml"))
    return _SPEC


def senaryo_cfg(anahtar: str):
    """Senaryo ayarlarını, eşik seçimi ve değerlendirme için kullanılan tohumları döndürür."""
    import run_campaign as RC
    sp = spec()
    sc = next(s for s in sp["scenarios"] if s["key"] == anahtar)
    return RC.scenario_config(sp, sc), list(sp["tuning_seeds"]), list(sc["eval_seeds"])


def dp_rl_coz(cfg: dict, gamma: float = 1.0, tta=None, sp=None, olay=None):
    """Kısıtlı DP modelini geriye doğru çözerek politikayı ve eylem maliyetlerini hesaplar.
    `gamma` günlük iskonto çarpanıdır. İkamenin beklemeye göre sağladığı tasarruf 1e-12 değerini aşarsa ikame seçilir."""
    from isn_ripple.baselines.dp_central import demand_pmf
    from isn_ripple.baselines.dp_rl_space import (SUBSTITUTE, WAIT, DPRlResult, _apply_action, _day_events,
                                                  rl_spec_from_cfg)
    sp = rl_spec_from_cfg(cfg, tta=tta) if sp is None else sp
    olay = _day_events if olay is None else olay
    ph = sp.ph
    pmf = demand_pmf(cfg)
    pmf_items = sorted(pmf.items())
    order_set = set(ph.order_days)
    T = ph.T
    memo, policy, Q, per_day = {}, {}, {}, {}
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))

    def V(t, m1, p, sup, col):
        if t >= T:
            return 0.0
        key = (t, m1, p, sup, col)
        if key in memo:
            return memo[key]
        per_day[t] = per_day.get(t, 0) + 1
        actions = (WAIT, SUBSTITUTE) if sp.rl_can_act(t) else (WAIT,)
        best, best_a = math.inf, WAIT
        q = [None, None]
        for a in actions:
            ext = _apply_action(sp, t, m1, col, a)
            if a == SUBSTITUTE and ext == tuple(col) + (0,):
                continue
            exp = 0.0
            if t in order_set:
                for d, pr in pmf_items:
                    m1n, pn, supn, coln, c, _ = olay(sp, t, m1, p, sup, ext, d)
                    exp += pr * (c + gamma * V(t + 1, m1n, pn, supn, coln))
            else:
                m1n, pn, supn, coln, c, _ = olay(sp, t, m1, p, sup, ext, 0)
                exp += c + gamma * V(t + 1, m1n, pn, supn, coln)
            q[a] = exp
            if exp < best - 1e-12:
                best, best_a = exp, a
        memo[key] = best
        policy[key] = best_a
        Q[key] = tuple(q)
        return best

    t0 = time.perf_counter()
    value = V(0, ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff))
    res = DPRlResult(value=round(value, 4), total=round(ph.n_firms * value, 4), n_states=len(memo),
                     n_states_max_day=max(per_day.values()), seconds=time.perf_counter() - t0, pmf=pmf,
                     policy=policy, spec=sp)
    return res, Q


def dp_rl_esit_mi(cfg: dict) -> dict:
    """İskontosuz çözümün değerini ve politikasını `solve_dp_rl_space` sonucuyla karşılaştırır."""
    from isn_ripple.baselines.dp_rl_space import solve_dp_rl_space
    ref = solve_dp_rl_space(cfg)
    res, _ = dp_rl_coz(cfg, 1.0)
    return {"depo_beklenen": ref.total, "bu_beklenen": res.total,
            "deger_ayni": bool(ref.total == res.total),
            "politika_ayni": bool(ref.policy == res.policy), "durum_sayisi": ref.n_states}


def model_yayilim(politika, sp, pmf, olay=None, gamma: float = 1.0, ziyaret=None):
    """Durum olasılıklarını ileriye doğru hesaplayarak politikanın beklenen ağ maliyetini bulur.
    `ziyaret` sözlüğü verilirse her karar anındaki durum olasılıklarını kaydeder."""
    from isn_ripple.baselines.dp_rl_space import _apply_action, _day_events
    olay = _day_events if olay is None else olay
    ph = sp.ph
    pmf_items = sorted(pmf.items())
    order_set = set(ph.order_days)
    dag = {(ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)): 1.0}
    top, carpan = 0.0, 1.0
    for t in range(ph.T):
        yeni = {}
        for (m1, p, sup, col), w in dag.items():
            if ziyaret is not None:
                ziyaret[(t, m1, p, sup, col)] = w
            a = politika(t, m1, p, sup, col)
            ext = _apply_action(sp, t, m1, col, a)
            for d, pr in (pmf_items if t in order_set else [(0, 1.0)]):
                m1n, pn, supn, coln, c, _ = olay(sp, t, m1, p, sup, ext, d)
                top += carpan * w * pr * c
                k = (m1n, pn, supn, coln)
                yeni[k] = yeni.get(k, 0.0) + w * pr
        dag = yeni
        carpan *= gamma
    return ph.n_firms * top


def tablo_fn(policy: dict):
    """Tabloda bulunmayan durumlarda beklemeyi seçen bir politika oluşturur."""
    return lambda t, m1, p, sup, col: policy.get((t, m1, p, sup, col), 0)


def ortam_durumu(env, i: int, ph) -> tuple:
    """Firmanın stoklarından ve yoldaki miktarlardan kısıtlı DP durumunu oluşturur.
    Kesinti sırasında varacağı için teslim edilemeyecek tedarik siparişlerini hesaba katmaz."""
    f = env.network.factories[i]
    now = float(env.env.now)
    sup = [0] * 2
    for arr, q in env.network.supplier.in_transit.get(i, []):
        k = int(math.ceil(arr - now - 1e-9))
        if ph.in_disr(int(round(arr))):
            continue
        assert 0 <= k < 2, ("Tedarik teslimatının zaman indeksi geçersiz", arr, now)
        sup[k] += int(q)
    col = [0] * ph.lt_ff
    for arr, q in env.network.collaboration.in_transit.get(i, []):
        k = int(math.ceil(arr - now - 1e-9))
        assert 0 <= k < ph.lt_ff, ("İş birliği teslimatının zaman indeksi geçersiz", arr, now)
        col[k] += int(q)
    return int(f.m1_inventory), int(f.p_inventory), tuple(sup), tuple(col)


def ortam_politikasi(fn, ph, sayac=None):
    """Kısıtlı DP politikasını simülasyondaki ajanlara uyarlar."""
    def pol(obs, env):
        acts = {}
        for i, ag in enumerate(env.agents):
            st = ortam_durumu(env, i, ph)
            a = fn(int(env.t), *st)
            if sayac is not None and a:
                sayac[0] += 1
            acts[ag] = env.code_for("substitute" if a else "wait")
        return acts
    return pol


def ortamda_olc(cfg: dict, fn, ph, seeds) -> list:
    """Politikayı verilen tohumlarla simülasyonda değerlendirir."""
    import run_campaign as RC
    return [float(RC._episode_parallel(cfg, ortam_politikasi(fn, ph), s, "local", True)["cost"]) for s in seeds]


def modelde_olc(cfg: dict, fn, sp, seeds, olay=None) -> list:
    """Politikanın maliyetini simülasyonla aynı siparişleri kullanarak kısıtlı DP modelinde hesaplar."""
    from isn_ripple.baselines.b3_oracle_env import demand_stream
    from isn_ripple.baselines.dp_rl_space import _apply_action, _day_events
    olay = _day_events if olay is None else olay
    ph = sp.ph
    order_set = set(ph.order_days)
    out = []
    for s in seeds:
        dem = demand_stream(cfg, s)
        top = 0.0
        for i in range(ph.n_firms):
            m1, p, sup, col = ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)
            for t in range(ph.T):
                ext = _apply_action(sp, t, m1, col, fn(t, m1, p, sup, col))
                q = int(dem.get((i, t), 0)) if t in order_set else 0
                m1, p, sup, col, c, _ = olay(sp, t, m1, p, sup, ext, q)
                top += c
        out.append(top)
    return out


def parcala_calistir(fn, isler: list, isci: int):
    if isci <= 1 or len(isler) <= 1:
        return [fn(i) for i in isler]
    with mp.get_context("spawn").Pool(isci) as havuz:
        return havuz.map(fn, isler, chunksize=max(1, len(isler) // (isci * 8)))


def tr(x, nd: int = 1) -> str:
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def ortalama_ga(xs) -> dict:
    """Ortalamayı ve normal yaklaşımla hesaplanan %95 güven aralığının yarı genişliğini döndürür."""
    import numpy as np
    a = np.asarray(xs, dtype=float)
    return {"ort": float(a.mean()), "n": int(a.size),
            "yg95": float(1.96 * a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0}
