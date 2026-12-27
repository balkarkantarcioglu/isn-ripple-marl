"""Yaşayabilirlik ağırlığı sıfır ve sekizken bekleme, koşulsuz ikame ve kısıtlı DP politikalarının beklenen maliyetlerini karşılaştırır."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass


def sabit_deger(res, eylem: int) -> float:
    """Sabit bir eylemin beklenen ağ maliyetini kısıtlı DP geçişleriyle hesaplar."""
    from isn_ripple.baselines import dp_rl_space as d
    sp, ph = res.spec, res.spec.ph
    pmf = sorted(res.pmf.items())
    od = set(ph.order_days)
    memo: dict = {}
    sys.setrecursionlimit(max(100000, sys.getrecursionlimit()))

    def V(t, m1, p, sup, col):
        if t >= ph.T:
            return 0.0
        k = (t, m1, p, sup, col)
        if k in memo:
            return memo[k]
        ext = d._apply_action(sp, t, m1, col, eylem)
        v = 0.0
        for q, pr in (pmf if t in od else [(0, 1.0)]):
            m, pp, s2, c2, c, _ = d._day_events(sp, t, m1, p, sup, ext, q)
            v += pr * (c + V(t + 1, m, pp, s2, c2))
        memo[k] = v
        return v

    return round(ph.n_firms * V(0, ph.init, ph.init, (0, 0), tuple([0] * ph.lt_ff)), 4)


def hesapla(kampanya: str = "g10") -> dict:
    import run_campaign as RC
    from isn_ripple.baselines import dp_rl_space as d
    spec = RC.load_spec(str(ROOT / "configs" / "campaign" / f"{kampanya}.yaml"))
    out = {}
    for key in ("det", "emp"):
        cfg = RC.scenario_config(spec, next(s for s in spec["scenarios"] if s["key"] == key))
        out[key] = {}
        for lam in (0.0, 8.0):
            r = d.solve_dp_rl_space(cfg, viability_weight=lam)
            out[key][f"lambda_{lam:g}"] = {"dp_rl": r.total, "bekleme": sabit_deger(r, d.WAIT),
                                           "kosulsuz_ikame": sabit_deger(r, d.SUBSTITUTE)}
    return {"kampanya": kampanya, "senaryolar": out}


def main() -> int:
    rep = hesapla()
    det = rep["senaryolar"]["det"]
    assert abs(det["lambda_8"]["bekleme"] - 2634.0) < 1e-6 and abs(det["lambda_8"]["kosulsuz_ikame"] - 2364.0) < 1e-6
    assert abs(det["lambda_0"]["bekleme"] - 1626.0) < 1e-6
    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "lambda0_kesin_g10.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# λ = 0'da müdahalesiz politika ile ikame politikalarının karşılaştırması (g10, kesin beklenen maliyet)", "",
          "| Senaryo | λ | Kısıtlı DP | Müdahalesiz politika | Koşulsuz ikame | Kısıtlı DP ile müdahalesiz politikanın maliyetleri eşit mi? |", "|---|---|---|---|---|---|"]
    for key, d in rep["senaryolar"].items():
        for lk, v in d.items():
            md.append(f"| {key} | {lk.split('_')[1]} | {v['dp_rl']:.4f} | {v['bekleme']:.4f} | {v['kosulsuz_ikame']:.4f} | "
                      f"{'evet' if abs(v['dp_rl'] - v['bekleme']) < 1e-6 else 'hayır'} |")
    (out / "lambda0_kesin_g10.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
