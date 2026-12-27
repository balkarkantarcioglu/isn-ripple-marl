"""Geleceği bilen planlayıcının dört senaryodaki maliyetlerini ve hizmet düzeylerini sınar."""

from __future__ import annotations

import pathlib

import pytest
import yaml

pulp = pytest.importorskip("pulp")

from isn_ripple.baselines.b3_milp_oracle import (  # noqa: E402
    EXPECTED_BOUNDS,
    SCENARIOS,
    build_and_solve,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs" / "baseline.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def results():
    """Dört senaryoyu birer kez çözer ve sonuçları testlere sunar."""
    out = {}
    for key, _label, kw in SCENARIOS:
        out[key] = build_and_solve(CFG, **kw)
    return out


def test_tum_senaryolar_optimal(results):
    for key, r in results.items():
        assert r["status"] == "Optimal", f"{key}: {r['status']}"


@pytest.mark.parametrize("key", [k for k, _, _ in SCENARIOS])
def test_pinli_sinirlar(results, key):
    """Her senaryonun maliyetini tezdeki değerle karşılaştırır."""
    assert results[key]["total_cost"] == pytest.approx(EXPECTED_BOUNDS[key], abs=0.1)


def test_tam_servis_talebi_karsilar(results):
    for key in ("bozulmasiz_serbest", "bozulmali_serbest_tamservis",
                "bozulmali_kisitli_tamservis"):
        r = results[key]
        assert r["fulfilled"] == pytest.approx(r["demand_total"])
        assert r["lost_units"] == pytest.approx(0.0)
        assert r["demand_total"] == 114


def test_sinir_siralamasi(results):
    """Kısıtlar arttıkça en düşük maliyetin azalmadığını doğrular."""
    a = results["bozulmasiz_serbest"]["total_cost"]
    b = results["bozulmali_serbest_min"]["total_cost"]
    c = results["bozulmali_serbest_tamservis"]["total_cost"]
    d = results["bozulmali_kisitli_tamservis"]["total_cost"]
    assert a < b <= c <= d


def test_terim_hizalamasi(results):
    """Stok, kayıp satış ve ikame maliyetlerinden amaç değerini hesaplar."""
    m = CFG["maliyet"]
    h, p, g = (m["cost_holding_per_unit_day"], m["cost_lost_sale_per_unit"],
               m["cost_substitute_premium"])
    assert (h, p, g) == (1.0, 5.0, 1.2)
    for key, r in results.items():
        toplam = r["holding_cost"] + r["lost_cost"] + r["sub_cost"]
        assert r["total_cost"] == pytest.approx(toplam, abs=0.3), key
        assert r["lost_cost"] == pytest.approx(p * r["lost_units"], abs=0.1), key
        assert r["sub_cost"] == pytest.approx(g * r["substitute_units"], abs=0.1), key
