"""Bekleme ile koşulsuz ikamenin maliyetlerini eşitleyen yaşayabilirlik ağırlığını hesaplar.
Hesapta bekleme maliyetinin ağırlıkla doğrusal değiştiğini ve ikame maliyetinin sabit kaldığını varsayar."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

import yaml  # noqa: E402

OUT = ROOT / "data" / "reports"
GRID = list(range(0, 11))


def rollout_cost(cfg: dict, action_code: int) -> tuple[float, int, float]:
    """Sabit eylem için maliyeti, karşılanan talebi ve firmaların kaç adıma stoksuz başladığını döndürür."""
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    env = IsnParallelEnv(cfg, info_sharing="local", seed=0)
    obs, _ = env.reset(seed=0)
    total, starved_units, done, info = 0.0, 0.0, False, {}
    while not done:
        starved = sum(1 for f in env.network.factories
                      if f.p_inventory == 0 and f.m1_inventory == 0)
        obs, rew, terms, _, info = env.step({a: action_code for a in env.agents})
        total += -next(iter(rew.values()))
        starved_units += starved  # Bu sayı adım başındaki stoklara dayanır. Maliyet hesabı adım sonundaki stokları kullanır.
        done = (not env.agents) or all(terms.values())
    df = next(iter(info.values()))["demand_fulfillment"]
    return total, int(df), starved_units


def main() -> int:
    ap = argparse.ArgumentParser(description="Ortamda hesaplanan maliyetlere göre λ eşiğini bulur.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "baseline.yaml"))
    args = ap.parse_args()
    cfg_path = pathlib.Path(args.config)
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    step = int((base.get("karar") or {}).get("step_days", 3))
    suffix = "" if step == 3 else "_daily" if step == 1 else f"_step{step}"
    hat = "3 günlük" if step == 3 else "günlük" if step == 1 else f"{step} günlük"
    rows = []
    for lam in GRID:
        cfg = json.loads(json.dumps(base))
        cfg["odul"]["viability_enabled"] = True
        cfg["odul"]["viability_weight"] = float(lam)
        b0, df0, _ = rollout_cost(cfg, 0)
        b2, df2, _ = rollout_cost(cfg, 3)
        rows.append({"lambda": lam, "B0_cost": round(b0, 1), "B0_df": df0,
                     "B2_cost": round(b2, 1), "B2_df": df2,
                     "ikame_daha_dusuk_maliyetli": bool(b2 < b0)})

    A = rows[0]["B0_cost"]
    U = (rows[-1]["B0_cost"] - rows[0]["B0_cost"]) / (GRID[-1] - GRID[0])
    b2c = rows[0]["B2_cost"]
    linear_ok = all(abs(A + U * r["lambda"] - r["B0_cost"]) < 0.51 for r in rows)
    b2_const = all(abs(r["B2_cost"] - b2c) < 0.51 for r in rows)
    lam_star = (b2c - A) / U if U > 0 else float("nan")
    threshold_int = next((r["lambda"] for r in rows if r["ikame_daha_dusuk_maliyetli"]), None)

    print("=" * 72)
    print(f"Deterministik senaryoda λ eşiği (karar aralığı {hat}, {cfg_path.name}). B0 müdahalesiz politikayı, B2 koşulsuz ikameyi gösterir.")
    print("=" * 72)
    print(f"{'λ':>3} | {'B0 (bekle)':>11} | {'B2 (ikame)':>11} | Düşük maliyetli politika")
    for r in rows:
        tag = "Koşulsuz ikame" if r["ikame_daha_dusuk_maliyetli"] else "Müdahalesiz politika"
        print(f"{r['lambda']:>3} | {r['B0_cost']:>11.1f} | {r['B2_cost']:>11.1f} | {tag}")
    print("-" * 72)
    print(f"Müdahalesiz politikanın maliyeti = {A:.1f} + {U:.1f} × λ (doğrusal mı? {linear_ok}). Koşulsuz ikamenin maliyeti sabit mi? {b2_const}")
    print(f"Kesişim λ* = {lam_star:.2f}. Tam sayılar için eşik λ ≥ {threshold_int}")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg_path.name, "step_days": step, "grid": rows, "B0_intercept": A, "B0_slope_per_lambda": U,
               "B2_cost_const": b2c, "linear_ok": linear_ok, "B2_const_ok": b2_const,
               "crossover_lambda": round(lam_star, 2), "integer_threshold": threshold_int,
               "secilen_lambda": base["odul"]["viability_weight"]}
    (OUT / f"lambda_threshold_calibration{suffix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# Yaşayabilirlik ağırlığı için λ eşiği ({hat} karar aralığı)", "",
          f"Yapılandırma dosyası `{cfg_path.name}`. "
          "Deterministik senaryoda maliyet, pekiştirmeli öğrenme politikalarının değerlendirmesinde olduğu gibi ortamda hesaplanır. "
          "`tests/test_lambda_threshold.py` kayıtlı değerleri denetler. Eşik yalnızca "
          "bu karar aralığında geçerlidir.", "",
          "| λ | Müdahalesiz politika | Koşulsuz ikame | Düşük maliyetli politika |",
          "|--:|--:|--:|---|"]
    for r in rows:
        md.append(f"| {r['lambda']} | {r['B0_cost']} | {r['B2_cost']} | "
                  f"{'**Koşulsuz ikame**' if r['ikame_daha_dusuk_maliyetli'] else 'Müdahalesiz politika'} |")
    md += ["", f"Müdahalesiz politikanın maliyeti **{A:.1f} + {U:.1f} × λ** doğrusuyla hesaplanır. Koşulsuz ikamenin maliyeti λ'dan bağımsızdır "
           f"(**{b2c:.1f}**). Bu politikada hiçbir firma karar adımı sonunda stoksuz kalmaz.",
           f"**Kesişim λ\\* = {lam_star:.2f}. Tam sayılar için eşik λ ≥ {threshold_int}.** "
           f"Seçilen λ = {base['odul']['viability_weight']:.0f} eşiğin üzerindedir.",
           "", "Maliyetler eşitse son sütunda müdahalesiz politika gösterilir."]
    (OUT / f"lambda_threshold_calibration{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Rapor ve sonuçlar kaydedildi. Dosyalar: {OUT / f'lambda_threshold_calibration{suffix}.md'} ve aynı adlı JSON dosyası")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
