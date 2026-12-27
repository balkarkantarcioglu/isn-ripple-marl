"""g8 deneyinde üretim, iş birliği, toparlanma ve rastgelelik seçeneklerini sınar."""

from __future__ import annotations

import copy
import pathlib
import statistics
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from isn_ripple.baselines.dp_rl_space import drive_env, solve_dp_rl_space  # noqa: E402
from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402
from isn_ripple.simulation import collaboration as collab_mod  # noqa: E402
from isn_ripple.simulation.env import IsnSimulation, _normalize_keys  # noqa: E402
from isn_ripple.topology.network import model_options  # noqa: E402

G8 = {"uretim.p_yenileme": "sevk_kadar", "karar.b1_zaman": "gun_basi",
      "disrupsiyon.pencere_baslangici": "gercek"}
TOPARLANMA = {"envanter.kayip_tedarik": "dusulur", "envanter.toparlanma_kontrolu": True,
              "uretim.dogrudan_uretim": "her_zaman"}
HEPSI = {**G8, **TOPARLANMA, "stokastisite.rng_akislari": "ayri"}


def _cfg(name="baseline_daily.yaml", stoch="deterministic", **ov) -> dict:
    c = _normalize_keys(yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8")))
    c["stochasticity"] = stoch
    if stoch == "empirical":
        c.setdefault("stokastisite", {})["demand_quantity_dist"] = "empirical"
    for k, v in ov.items():
        a, b = k.split(".")
        c.setdefault(a, {})[b] = v
    return c


def _with(cfg: dict, ov: dict) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in ov.items():
        a, b = k.split(".")
        c.setdefault(a, {})[b] = v
    return c


def _episode(cfg, policy, seed, *, emulate_b1=False):
    """Seçilen politikayı çalıştırır ve sonuçlarını özetler."""
    manual = policy != "B1" or emulate_b1
    env = IsnParallelEnv(copy.deepcopy(cfg), collab_manual=manual, seed=seed)
    env.reset(seed=seed)
    total = 0.0
    while env.agents:
        if emulate_b1 and env.network.supplier.is_disrupted:
            col = env.network.collaboration
            for f in env.network.factories:
                pos = f.m1_inventory + f.pending_collab
                if pos <= f.s:
                    need = f.S - pos
                    f.pending_collab += need
                    env.env.process(col._fulfill(f.factory_id, need))
        acts = {a: (3 if policy == "B2" else 0) for a in env.agents}
        _, r, _, _, _ = env.step(acts)
        total += -r[env.possible_agents[0]]
    return round(total, 6), env


def test_varsayilanlar_eski_davranis():
    assert model_options(_cfg()) == {
        "p_yenileme": "tek_birim", "dogrudan_uretim": "pencerede", "b1_zaman": "gun_sonu",
        "pencere_baslangici": "sabit", "kayip_tedarik": "kayitta_kalir", "toparlanma_kontrolu": False}


@pytest.mark.parametrize("key,val", [("uretim.p_yenileme", "iki_birim"), ("karar.b1_zaman", "oglen"),
                                     ("disrupsiyon.pencere_baslangici", "58"),
                                     ("envanter.kayip_tedarik", "sil"),
                                     ("envanter.toparlanma_kontrolu", "evet"),
                                     ("uretim.dogrudan_uretim", "bazen"),
                                     ("stokastisite.rng_akislari", "uc")])
def test_gecersiz_deger_kosumu_baslatmaz(key, val):
    with pytest.raises(ValueError):
        IsnParallelEnv(_cfg(stoch="full", **{key: val}), seed=0).reset(seed=0)


def test_sevk_kadar_kesintisiz_kayip_sifir():
    """Kesinti yokken hedef stoktan küçük ampirik siparişlerin kaybolmadığını doğrular."""
    eski = _cfg(stoch="empirical")
    yeni = _with(eski, {"uretim.p_yenileme": "sevk_kadar"})
    kayip_eski, kayip_yeni = [], []
    for s in range(50):
        kayip_eski.append(IsnSimulation(copy.deepcopy(eski), seed=s, disrupt_active=False).run()["lost_sales"])
        r = IsnSimulation(copy.deepcopy(yeni), seed=s, disrupt_active=False).run()
        kayip_yeni.append(r["lost_sales"])
        assert r["demand_fulfillment"] == 114
    assert sum(kayip_yeni) == 0
    assert statistics.mean(kayip_eski) > 20


@pytest.mark.parametrize("ov", [G8, HEPSI])
def test_replikasyon_114_78_yeni_kurallarla(ov):
    """Birimlik siparişlerde üretim ve toparlanma ayarları replikasyon sonucunu değiştirmez."""
    c = _with(_normalize_keys(yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))), ov)
    assert IsnSimulation(copy.deepcopy(c), disrupt_active=False).run()["demand_fulfillment"] == 114
    assert IsnSimulation(copy.deepcopy(c), disrupt_active=True).run()["demand_fulfillment"] == 78


@pytest.mark.parametrize("ov", [G8, HEPSI])
def test_deterministik_gunluk_pinler(ov):
    """Gün başında karar veren B1 ile diğer referans politikaların günlük maliyetlerini doğrular."""
    c = _cfg(**{k: v for k, v in ov.items()})
    assert _episode(c, "B0", 0)[0] == pytest.approx(2634.0)
    assert _episode(c, "B2", 0)[0] == pytest.approx(2364.0)
    assert _episode(c, "B1", 0)[0] == pytest.approx(2322.6)
    assert _episode(_with(c, {"karar.b1_zaman": "gun_sonu"}), "B1", 0)[0] == pytest.approx(2360.4)


@pytest.mark.parametrize("name,stoch", [("baseline_daily.yaml", "deterministic"),
                                        ("baseline_daily.yaml", "empirical"),
                                        ("baseline_daily_hard1.yaml", "empirical"),
                                        ("baseline_daily_partial.yaml", "empirical"),
                                        ("baseline_daily.yaml", "full")])
def test_b1_gun_basi_adim_sinirina_esit(name, stoch):
    """B1 kuralı aynı anda uygulandığında otomatik ve dışarıdan verilen kararların sonuçları eşleşir."""
    c = _cfg(name, stoch, **HEPSI)
    for s in range(1 if stoch == "deterministic" else 15):
        a, _ = _episode(c, "B1", s)
        b, _ = _episode(c, "B1", s, emulate_b1=True)
        assert a == b, (name, stoch, s, a, b)


def test_b1_gun_basi_paylasimsiz_b2ye_esit(monkeypatch):
    """Paylaşım devre dışıyken gün başında karar veren B1 ile koşulsuz ikame aynı sonucu verir."""
    def ikame_yalniz(self, factory_id, quantity):
        yield self.env.timeout(self.lt_ff)
        sub = min(quantity, self.sub_remaining)
        if sub > 0:
            self.sub_remaining -= sub
            self.substitute_events += 1
            self.substitute_units += sub
        f = self.network.factories[factory_id]
        f.m1_inventory += sub
        f.pending_collab -= quantity
    for name, stoch, n in (("baseline_daily.yaml", "deterministic", 1),
                           ("baseline_daily.yaml", "empirical", 15),
                           ("baseline_daily_hard1.yaml", "empirical", 15)):
        c = _cfg(name, stoch, **G8)
        b2 = [_episode(c, "B2", s)[0] for s in range(n)]
        monkeypatch.setattr(collab_mod.CollaborationController, "_fulfill", ikame_yalniz)
        b1 = [_episode(c, "B1", s)[0] for s in range(n)]
        monkeypatch.undo()
        assert b1 == b2, (name, stoch)


def test_pencere_gercek_sabit_baslangicta_ayni():
    for stoch in ("deterministic", "empirical", "demand_only"):
        c = _cfg(stoch=stoch, **{"uretim.p_yenileme": "sevk_kadar"})
        g = _with(c, {"disrupsiyon.pencere_baslangici": "gercek"})
        for pol in ("B0", "B1", "B2"):
            for s in range(1 if stoch == "deterministic" else 5):
                assert _episode(c, pol, s)[0] == _episode(g, pol, s)[0]


def test_pencere_gercek_full_kipte_fiili_baslangic():
    """Kesinti erken başladığında iş birliği penceresi gerçek başlangıç gününde açılır."""
    c = _cfg(stoch="full", **{"uretim.p_yenileme": "sevk_kadar"})
    bulundu = False
    for s in range(40):
        for mode in ("sabit", "gercek"):
            env = IsnParallelEnv(_with(c, {"disrupsiyon.pencere_baslangici": mode}), seed=s)
            env.reset(seed=s)
            while env.agents and not env.network.supplier.is_disrupted:
                env.step({a: 0 for a in env.agents})
            since = env.network.supplier.disrupted_since
            f = env.network.factories[0]
            if since is not None and since < 57.0 and env.env.now < 58:
                bulundu = True
                assert f._collab_window_open() == (mode == "gercek")
                assert env.network.collaboration._window_open() == (mode == "gercek")
    assert bulundu


def test_toparlanma_secenekleri_ana_ufukta_maliyeti_degistirmez():
    """Son sipariş 117. günde verildiği için 118. gündeki toparlanma teslimatları etkilemez."""
    for stoch in ("deterministic", "empirical"):
        c = _cfg(stoch=stoch, **G8)
        t = _with(c, TOPARLANMA)
        for pol in ("B0", "B1", "B2"):
            for s in range(1 if stoch == "deterministic" else 10):
                assert _episode(c, pol, s)[0] == _episode(t, pol, s)[0], (stoch, pol, s)


def test_kayip_tedarik_kayittan_duser():
    """Kaybolan tedarik siparişi açık siparişlerden düşülür."""
    hayalet = {"kayitta_kalir": 0, "dusulur": 0}
    for kip in hayalet:
        c = _cfg(stoch="empirical", **{"uretim.p_yenileme": "sevk_kadar", "envanter.kayip_tedarik": kip})
        for s in range(20):
            _, env = _episode(c, "B0", s)
            hayalet[kip] += sum(f.pending_m1_orders > 0 for f in env.network.factories)
    assert hayalet["kayitta_kalir"] > 0 and hayalet["dusulur"] == 0, hayalet


def test_kisa_kesintide_toparlanma_kilitlenmesi_kalkar():
    """Kırk günlük kesintinin ardından sevkiyatın yeniden başlamasını sınar."""
    c = _cfg(**G8)
    c["disrupsiyon"]["disrupt_recovery_duration"] = 40
    eski = _episode(c, "B0", 0)[1]
    yeni = _episode(_with(c, TOPARLANMA), "B0", 0)[1]
    assert len(yeni.metrics.deliveries) > len(eski.metrics.deliveries)
    assert yeni.metrics.summary()["lost_sales"] < eski.metrics.summary()["lost_sales"]


def _demand_trace(cfg, policy, seed):
    env = IsnParallelEnv(copy.deepcopy(cfg), collab_manual=policy != "B1", seed=seed)
    env.reset(seed=seed)
    seen = []
    orig = env.metrics.record_demand

    def rec(order):
        seen.append((order.customer_id, round(order.placed_at, 6), int(order.quantity)))
        orig(order)
    env.metrics.record_demand = rec
    while env.agents:
        env.step({a: (3 if policy == "B2" else 0) for a in env.agents})
    return seen


def test_ayri_akis_full_kipte_talep_politikadan_bagimsiz():
    c = _cfg(stoch="empirical", **HEPSI)
    c["stochasticity"] = "full"
    tek = _with(c, {"stokastisite.rng_akislari": "tek"})
    tek_fark = 0
    for s in range(10):
        a = [_demand_trace(c, p, s) for p in ("B0", "B1", "B2")]
        assert a[0] == a[1] == a[2], s
        b = [_demand_trace(tek, p, s) for p in ("B0", "B1", "B2")]
        tek_fark += int(not (b[0] == b[1] == b[2]))
    assert tek_fark > 0  # Tek akışta politikanın kararları sonraki talep çekilişlerini etkileyebilir.


def test_ayri_akis_talep_kiplerinde_bit_birebir():
    for stoch in ("empirical", "demand_only"):
        c = _cfg(stoch=stoch, **G8)
        a = _with(c, {"stokastisite.rng_akislari": "ayri"})
        for s in range(5):
            assert _episode(c, "B1", s)[0] == _episode(a, "B1", s)[0]
            assert _demand_trace(c, "B0", s) == _demand_trace(a, "B0", s)


@pytest.mark.parametrize("name,stoch", [("baseline_daily.yaml", "deterministic"),
                                        ("baseline_daily.yaml", "empirical"),
                                        ("baseline_daily_partial.yaml", "empirical"),
                                        ("baseline_daily.yaml", "demand_only")])
def test_dp_rl_ortamda_birebir(name, stoch):
    c = _cfg(name, stoch, **HEPSI)
    res = solve_dp_rl_space(c)
    for s in range(1 if stoch == "deterministic" else 8):
        e = drive_env(res, c, seed=s)
        assert e["state_mismatches"] == [], (name, stoch, s, e["state_mismatches"][:3])
    if stoch == "deterministic":
        assert res.total == pytest.approx(1718.4)
        assert drive_env(res, c, seed=0)["total_cost"] == pytest.approx(1718.4)


def test_dp_rl_toparlanma_ufuk_icinde_reddeder():
    c = _cfg(**HEPSI)
    c["disrupsiyon"]["disrupt_recovery_duration"] = 40
    with pytest.raises(NotImplementedError):
        solve_dp_rl_space(c)


def test_kampanya_config_overrides_uygulanir():
    import argparse

    import run_campaign as rc
    spec = rc.load_spec(str(ROOT / "configs" / "campaign" / "g8.yaml"), argparse.Namespace(
        smoke=False, timesteps=None, train_n=None, eval_n=None, out_root=None, phases=None, scenarios=None))
    assert spec["out_root"] == "data/campaign/g8"
    for sc in spec["scenarios"]:
        cfg = rc.scenario_config(spec, sc)
        assert model_options(cfg) == {
            "p_yenileme": "sevk_kadar", "dogrudan_uretim": "her_zaman", "b1_zaman": "gun_basi",
            "pencere_baslangici": "gercek", "kayip_tedarik": "dusulur", "toparlanma_kontrolu": True}, sc["key"]
        assert cfg["stokastisite"]["rng_akislari"] == "ayri"
    lam2 = next(sc for sc in spec["scenarios"] if sc["key"] == "lam2")
    assert rc.scenario_config(spec, lam2)["odul"]["viability_weight"] == 2.0
    g7 = rc.load_spec(str(ROOT / "configs" / "campaign" / "g7.yaml"), argparse.Namespace(
        smoke=False, timesteps=None, train_n=None, eval_n=None, out_root=None, phases=None, scenarios=None))
    assert g7["config_overrides"] == {}
    assert model_options(rc.scenario_config(g7, g7["scenarios"][0]))["p_yenileme"] == "tek_birim"


def test_ortak_dp_eszamanlilik_siniri():
    """Ortak DP işleri sınıra ulaşınca sıradaki diğer işlerin başlayabildiğini doğrular."""
    import run_campaign as rc
    J = rc.Job
    agir = [J("exact", 2, f"hard{i}", "dp_rl", 0, f"x{i}", ("joint",)) for i in (1, 2, 3)]
    hafif = J("exact", 2, "hard1", "oracle", 0, "o0")
    kuyruk = agir + [hafif]
    hazir = lambda j: True  # noqa: E731
    assert rc._pick_next(kuyruk, hazir, [], 2) is agir[0]
    assert rc._pick_next(kuyruk[1:], hazir, [agir[0]], 2) is agir[1]
    assert rc._pick_next(kuyruk[2:], hazir, agir[:2], 2) is hafif
    assert rc._pick_next(kuyruk[2:], hazir, agir[:2], None) is agir[2]
    assert not rc._is_heavy(hafif) and all(rc._is_heavy(j) for j in agir)
