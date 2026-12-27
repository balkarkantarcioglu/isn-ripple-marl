"""Kısıtlı DP politikasının gün sonu stoklarını ölçer.
58. günden 119. güne kadar malzeme ve ürün stoklarını toplar ve her iki stokun da sıfır olduğu günleri firma bazında sayıp toplar."""

from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import olcum_ortak as O  # noqa: E402
import dp_rl_politika_yapisi as Y  # noqa: E402


def _is(arg):
    scen, seeds = arg
    import run_campaign as RC
    sp = O.spec()
    sc = next(s for s in sp["scenarios"] if s["key"] == scen)
    cfg = RC.scenario_config(sp, sc)
    res, _ = O.dp_rl_coz(cfg)
    fn = O.ortam_politikasi(O.tablo_fn(res.policy), res.spec.ph)
    r = []
    for s in seeds:
        ep = RC._episode_parallel(cfg, fn, s, "local", True)
        top = np.asarray(ep["m1"])[59:121] + np.asarray(ep["p"])[59:121]
        r.append((float(ep["cost"]), float(top.sum()), int((top == 0).sum())))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--senaryo", default="emp")
    ap.add_argument("--baslangic", type=int, default=700000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--out", default="data/reports/g11t/dp_rl_stok_emp.json")
    a = ap.parse_args()
    seeds = [0] if a.senaryo.startswith("det") else list(range(a.baslangic, a.baslangic + a.n))
    parca = [seeds[i::a.isci * 2] for i in range(a.isci * 2)] if len(seeds) > 1 else [seeds]
    with mp.get_context("spawn").Pool(a.isci) as h:
        ham = [x for p in h.map(_is, [(a.senaryo, p) for p in parca if p]) for x in p]
    c, st, sz = map(np.array, zip(*ham))
    out = {"uretici": "experiments/dp_rl_stok.py", "senaryo": a.senaryo, "n": len(seeds),
           "pencere": "58..119. günlerin sonu (yörünge noktaları 59..120)",
           "maliyet": float(c.mean()), "stok_gun": float(st.mean()), "stoksuz_firma_gun": float(sz.mean())}
    print(out)
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
