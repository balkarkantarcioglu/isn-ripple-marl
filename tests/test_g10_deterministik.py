"""Deterministik g10 deneyinin simülasyon ve kesin çözüm sonuçlarını doğrular."""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments")]

import run_campaign as RC  # noqa: E402
from isn_ripple.baselines import dp_rl_space as d  # noqa: E402

SPEC = RC.load_spec(str(ROOT / "configs" / "campaign" / "g10.yaml"))


def _cfg(key: str) -> dict:
    return RC.scenario_config(SPEC, next(s for s in SPEC["scenarios"] if s["key"] == key))


@pytest.fixture(scope="module")
def det_res():
    return d.solve_dp_rl_space(_cfg("det"))


def test_dp_rl_det_pin(det_res):
    assert det_res.spec.p_rule == "hedefe_tamamla"
    assert det_res.total == pytest.approx(1821.6, abs=1e-6)
    e = d.drive_env(det_res, _cfg("det"), seed=0)
    assert e["total_cost"] == pytest.approx(1821.6, abs=1e-6)
    assert not e["state_mismatches"] and e["df"] == 114 and e["substitute_units"] == 48 and e["lost_orders"] == 0


def test_gecis_ornegi_uretici():
    import dp_gecis_ornegi as G
    m = G.gecis_ornegi("g10")
    assert m["ag_toplam"] == pytest.approx(1821.6, abs=1e-6)
    assert m["ikame_gunleri"] == [74, 86, 98, 110]
    r78 = next(r for r in m["gunler"] if r["gun"] == 78)
    assert r78["once"][:2] == [0, 1] and r78["once"][3] == [4, 0, 0, 0] and r78["sonra"][:2] == [0, 4]
    assert r78["maliyet"] == pytest.approx(8.8, abs=1e-9)


def denklem(sp, t, a, M, P, Y, X, q):
    """Uyum süresi sıfırken kısıtlı DP geçişini tezdeki denklemle hesaplar."""
    ph = sp.ph
    I0, s, S, T = ph.init, sp.s, sp.S, ph.T
    D = set(range(ph.d_start, ph.d_start + ph.d_dur))
    poz = M + sum(X)
    x = S - poz if (a == d.SUBSTITUTE and sp.rl_can_act(t) and poz <= s and t + ph.lt_ff < T) else 0
    xK = X[0]
    e1 = min(max(0, I0 - P), M + xK)
    Mh, Ph = M + xK - e1, P + e1
    u = 0
    if q > 0 and Ph >= q:
        Mc, Pc = Mh, Ph - q
    elif q > 0 and Ph < q <= Mh:
        Mc, Pc = Mh - q, Ph
    else:
        Mc, Pc = Mh, Ph
        u = 1 if q > 0 else 0
    e2 = min(max(0, I0 - Pc), Mc)
    Mt, Pt = Mc - e2, Pc + e2
    y2 = S - (Mt + Y[0] + Y[1]) if (q > 0 and u == 0 and t not in D and Mt + Y[0] + Y[1] <= s) else 0
    e3 = min(max(0, I0 - Pt), Mt + Y[0])
    Mn, Pn = Mt + Y[0] - e3, Pt + e3
    y3 = S - (Mn + Y[1] + y2) if (Y[0] > 0 and t not in D and Mn + Y[1] + y2 <= s) else 0
    y = y2 + y3
    Yn = (Y[1], y if (t + ph.lt_sf not in D and t + ph.lt_sf < T) else 0)
    Xn = (X[1], X[2], X[3], x)
    c = ph.g * xK + ph.p * u + ph.h * (Mn + Pn) + (ph.lam if Mn == 0 and Pn == 0 else 0.0)
    return Mn, Pn, Yn, Xn, c


@pytest.mark.parametrize("scen", ["det", "emp", "lam0", "poisson"])
def test_tez_denklemi_kodla_birebir(scen):
    cfg = _cfg(scen)
    res = d.solve_dp_rl_space(cfg)
    sp, ph = res.spec, res.spec.ph
    assert sp.p_rule == "hedefe_tamamla" and sp.tta == 0 and ph.rule == "all_or_nothing" and ph.step == 1
    qs = sorted(q for q, pr in res.pmf.items() if pr > 0)
    od = set(ph.order_days)
    n = 0
    for (t, m1, p, sup, col) in res.policy:
        for a in (d.WAIT, d.SUBSTITUTE):
            ext = d._apply_action(sp, t, m1, col, a)
            for q in (qs if t in od else [0]):
                kod = d._day_events(sp, t, m1, p, sup, ext, q)
                biz = denklem(sp, t, a, m1, p, sup, col, q)
                assert (kod[0], kod[1], kod[2], kod[3]) == biz[:4], (scen, t, m1, p, sup, col, a, q)
                assert kod[4] == pytest.approx(biz[4], abs=1e-9)
                n += 1
    assert n > 1000


def test_lambda0_kesin():
    import lambda0_kesin as L
    r = L.hesapla("g10")["senaryolar"]
    assert r["det"]["lambda_0"] == {"dp_rl": 1626.0, "bekleme": 1626.0, "kosulsuz_ikame": 2364.0}
    assert r["det"]["lambda_8"]["dp_rl"] == pytest.approx(1821.6, abs=1e-6)
    assert r["emp"]["lambda_0"]["dp_rl"] == pytest.approx(1544.7361, abs=1e-4)
    assert r["emp"]["lambda_0"]["bekleme"] == pytest.approx(r["emp"]["lambda_0"]["dp_rl"], abs=1e-9)
    assert r["emp"]["lambda_0"]["kosulsuz_ikame"] == pytest.approx(2228.1184, abs=1e-4)


def test_paylasim_payi_det():
    import paylasim_payi_det as P
    r = P.hesapla()["uyum_suresi"]
    r0 = r["0"]
    assert r0["ayni_yorunge"]
    for pol in ("B1_kural", "B2_kosulsuz_ikame"):
        v = r0[pol]
        assert (v["maliyet"], v["df"], v["istek_sayisi"], v["istenen_birim"], v["paylasim_birimi"], v["ikame_birimi"]) \
            == (2364.0, 114, 30, 60, 0, 60)
    assert r["14"]["B1_kural"]["paylasim_birimi"] == 0 and r["28"]["B1_kural"]["paylasim_birimi"] == 0
    assert r["14"]["B1_kural"]["df"] == 114 and r["28"]["B1_kural"]["df"] == 105


def test_maliyet_kalemleri_det():
    import izleme_ortak as T
    k = {ad: T.maliyet_kalemleri(T.izle(pol, kesinti=ks)) for ad, pol, ks in
         [("kesintisiz", "b0_noop", False), ("B0", "b0_noop", True), ("B1", "b1_kural", True), ("B2", "b2_ikame", True)]}
    assert k["kesintisiz"] == {"tasima": 2472.0, "kayip": 0.0, "ikame": 0.0, "yasayabilirlik": 0.0}
    assert k["B0"] == pytest.approx({"tasima": 1431.0, "kayip": 195.0, "ikame": 0.0, "yasayabilirlik": 1008.0})
    for b in ("B1", "B2"):
        assert k[b] == pytest.approx({"tasima": 2292.0, "kayip": 0.0, "ikame": 72.0, "yasayabilirlik": 0.0})
