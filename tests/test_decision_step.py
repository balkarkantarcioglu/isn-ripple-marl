"""Günlük ve üç günlük karar aralıklarının gözlemlere, teslimatlara ve maliyetlere etkisini sınar.
Stok maliyeti hesaplanırken karar anlarında ölçülen stok, adımın gün sayısıyla çarpılır.
"""

from __future__ import annotations

import copy
import pathlib

import pytest
import yaml

pytest.importorskip("pettingzoo")

from isn_ripple.rl.pettingzoo_env import IsnParallelEnv  # noqa: E402
from isn_ripple.simulation.env import IsnSimulation, decision_settings  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG_ESKI = ROOT / "configs" / "baseline.yaml"
CFG_GUNLUK = ROOT / "configs" / "baseline_daily.yaml"


def _yukle(p: pathlib.Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


@pytest.fixture
def uc_gunluk() -> dict:
    return _yukle(CFG_ESKI)


@pytest.fixture
def gunluk() -> dict:
    return _yukle(CFG_GUNLUK)


def _kosum(config: dict, aksiyon: int, *, manual: bool = True, seed: int = 0) -> dict:
    """Sabit bir eylemle veya otomatik denetleyiciyle simülasyonu çalıştırıp sonuçları özetler."""
    env = IsnParallelEnv(config, seed=seed, collab_manual=manual)
    env.reset(seed=seed)
    toplam, bitti, adim, info = 0.0, False, 0, {}
    while not bitti:
        _, odul, term, _, info = env.step({a: aksiyon for a in env.agents})
        toplam += float(next(iter(odul.values())))
        bitti = (not env.agents) or all(term.values())
        adim += 1
    return {
        "maliyet": -toplam,
        "df": next(iter(info.values()))["demand_fulfillment"],
        "adim": adim,
        "kayip": len(env.metrics.lost_sales),
        "ikame": env.network.collaboration.substitute_units,
        "paylasim": env.network.collaboration.share_events,
    }


def test_uc_gunluk_karar_ayarlari(uc_gunluk):
    """Replikasyonda ajan üç günde bir karar verir ve talep fazını gözlemlemez."""
    k = decision_settings(uc_gunluk)
    assert k == {"step_days": 3, "phase_feature": False, "b1_loop_days": 1}, (
        "baseline.yaml dosyasındaki karar ayarları yayımlanan sonuçlarda kullanılan ayarlardan farklı. "
        "Günlük kararlar için baseline_daily.yaml dosyasını kullanın."
    )


def test_karar_ayari_yoksa_uc_gunluk(uc_gunluk):
    """Karar ayarları belirtilmediğinde replikasyon değerleri geçerlidir."""
    c = copy.deepcopy(uc_gunluk)
    del c["karar"]
    env = IsnParallelEnv(c)
    assert (env.step_days, env.phase_feature, env._obs_dim) == (3, False, 6)


@pytest.mark.parametrize(
    "ad, aksiyon, manual, beklenen",
    [
        ("B0_noop", 0, True, 2742.0),
        ("B2_ikame", 3, True, 2404.8),
        ("B1_kural", 0, False, 2528.4),
    ],
)
def test_eski_hat_maliyet_pinleri(uc_gunluk, ad, aksiyon, manual, beklenen):
    """Üç günlük karar aralığında referans politikaların maliyetlerini doğrular."""
    r = _kosum(uc_gunluk, aksiyon, manual=manual)
    assert r["maliyet"] == pytest.approx(beklenen, abs=1e-6), f"{ad} için hesaplanan maliyet kayıtlı değerle uyuşmadı."
    assert r["adim"] == 40, "3 günlük adımda 120/3 = 40 karar bekleniyor"


def test_eski_hat_gozlem_boyutlari(uc_gunluk):
    """Replikasyonda yerel, paylaşımlı ve merkezi gözlemlerin boyutlarını sınar."""
    pytest.importorskip("gymnasium")
    from isn_ripple.rl.gym_env import IsnGymEnv

    assert IsnParallelEnv(uc_gunluk, info_sharing="local")._obs_dim == 6
    assert IsnParallelEnv(uc_gunluk, info_sharing="shared")._obs_dim == 8
    assert IsnGymEnv(uc_gunluk).observation_space.shape == (9,)


def test_gunluk_hat_karar_blogu(gunluk):
    k = decision_settings(gunluk)
    assert k == {"step_days": 1, "phase_feature": True, "b1_loop_days": 1}


def test_gunluk_hat_yalniz_karar_blogunda_ayrisir(uc_gunluk, gunluk):
    """İki yapılandırmanın yalnızca karar ayarlarında ayrıldığını doğrular."""
    farklar = {k for k in set(uc_gunluk) | set(gunluk) if uc_gunluk.get(k) != gunluk.get(k)}
    assert farklar == {"karar"}, f"Beklenmeyen fark: {farklar - {'karar'}}"


@pytest.mark.parametrize(
    "ad, aksiyon, manual, beklenen",
    [
        ("B0_noop", 0, True, 2634.0),
        ("B2_ikame", 3, True, 2364.0),
        ("B1_kural", 0, False, 2360.4),
    ],
)
def test_gunluk_hat_maliyet_pinleri(gunluk, ad, aksiyon, manual, beklenen):
    """Günlük kararlarda deterministik maliyetleri doğrular."""
    r = _kosum(gunluk, aksiyon, manual=manual)
    assert r["maliyet"] == pytest.approx(beklenen, abs=1e-6), f"{ad} için günlük kararlarla hesaplanan maliyet kayıtlı değerle uyuşmadı."
    assert r["adim"] == 120, "Günlük karar aralığında 120 karar bekleniyor."


def test_gunluk_hat_gozlem_boyutlari(gunluk):
    """Talep fazı her gözleme iki bileşen ekler."""
    pytest.importorskip("gymnasium")
    from isn_ripple.rl.gym_env import IsnGymEnv

    assert IsnParallelEnv(gunluk, info_sharing="local")._obs_dim == 8
    assert IsnParallelEnv(gunluk, info_sharing="shared")._obs_dim == 10
    assert IsnGymEnv(gunluk).observation_space.shape == (11,)


def test_faz_ozelligi_donguseldir(gunluk):
    """Fazın sinüs ve kosinüs değerleri her talep döneminde tekrarlanır."""
    import numpy as np

    env = IsnParallelEnv(gunluk, info_sharing="local")
    env.reset(seed=0)
    P = int(gunluk["talep"]["demand_period_days"])
    faz = []
    for _ in range(2 * P):
        env.step({a: 0 for a in env.agents})
        faz.append(env._obs(0)[-2:].copy())
    assert np.allclose(faz[0], faz[P]), "Faz P günde bir tekrarlanmalı."
    assert not np.allclose(faz[0], faz[1]), "Ardışık günlerin fazları farklı olmalı."


def test_eski_hatta_faz_ozelligi_sabit(uc_gunluk):
    """Karar aralığı talep dönemine eşitse faz sabit kalır."""
    import numpy as np

    env = IsnParallelEnv(uc_gunluk, info_sharing="local", phase_feature=True)
    env.reset(seed=0)
    faz = []
    for _ in range(4):
        env.step({a: 0 for a in env.agents})
        faz.append(env._obs(0)[-2:].copy())
    assert all(np.allclose(faz[0], f) for f in faz), (
        "3 günlük karar aralığında faz sabit kalmalı."
    )


def test_replikasyon_kadanstan_bagimsiz(uc_gunluk, gunluk):
    """Karar aralığı replikasyonda karşılanan sipariş sayısını değiştirmez."""
    for c in (uc_gunluk, gunluk):
        assert IsnSimulation(c, seed=42, disrupt_active=False,
                             collaboration_active=False).run()["demand_fulfillment"] == 114
        assert IsnSimulation(c, seed=42, disrupt_active=True,
                             collaboration_active=False).run()["demand_fulfillment"] == 78
        assert IsnSimulation(c, seed=42, disrupt_active=True, collaboration_active=True,
                             tta=28).run()["demand_fulfillment"] == 105


@pytest.mark.parametrize("ad, aksiyon, manual", [("B0_noop", 0, True), ("B1_kural", 0, False)])
def test_yorunge_kadanstan_bagimsiz(uc_gunluk, gunluk, ad, aksiyon, manual):
    """Stok ölçüm sıklığı B0 ve B1 için teslimat sayısını değiştirmeden maliyeti etkiler."""
    a = _kosum(uc_gunluk, aksiyon, manual=manual)
    b = _kosum(gunluk, aksiyon, manual=manual)
    for alan in ("df", "kayip", "ikame", "paylasim"):
        assert a[alan] == b[alan], f"{ad}: '{alan}' karar aralığına göre değişti ({a[alan]} ve {b[alan]})"
    assert a["maliyet"] != b["maliyet"], "Hesap aralıkları farklı olduğu için maliyetlerin farklı olması beklenir."


def test_kadans_ikame_firsatini_artirir(uc_gunluk, gunluk):
    """Koşulsuz ikamede günlük kararlar ikame miktarını artırır."""
    assert _kosum(uc_gunluk, 3)["ikame"] == 54
    assert _kosum(gunluk, 3)["ikame"] == 60


def test_b1_loop_days_varsayilani_davranisi_degistirmez(uc_gunluk):
    """B1 için günlük karar döngüsünün maliyetini doğrular."""
    c = copy.deepcopy(uc_gunluk)
    c["karar"]["b1_loop_days"] = 1
    assert _kosum(c, 0, manual=False)["maliyet"] == pytest.approx(2528.4, abs=1e-6)


def test_b1_kadansi_gercekten_etkili(gunluk):
    """Bu senaryoda B1 üç günde bir karar verdiğinde de 114 siparişi karşılar."""
    c = copy.deepcopy(gunluk)
    c["karar"]["b1_loop_days"] = 3
    r = _kosum(c, 0, manual=False)
    assert r["df"] == 114
    assert r["maliyet"] == pytest.approx(2309.6, abs=1e-6)


def test_gecersiz_karar_ayarlari_reddedilir(gunluk):
    for alan, deger in (("step_days", 0), ("b1_loop_days", 0)):
        c = copy.deepcopy(gunluk)
        c["karar"][alan] = deger
        with pytest.raises(ValueError):
            decision_settings(c)
