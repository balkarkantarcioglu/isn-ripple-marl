"""Paylaşım öncelikli kuralı ve koşulsuz ikameyi iki farklı firma sırasında karşılaştırır.
Sıra hem isteklerin açılmasını hem de stok verecek firmaların hangi sırayla deneneceğini belirler."""

from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
from isn_ripple.simulation import collaboration as C
from isn_ripple.rl import pettingzoo_env as PZ

TERS = {"on": False}
_orig_step = PZ.IsnParallelEnv.step

def _fs(net):
    """Firma listesini değiştirmeden döngülerde kullanılacak sırayı belirler."""
    return list(reversed(net.factories)) if TERS["on"] else list(net.factories)

# Sıra değişikliği yalnızca firma döngülerini etkiler. Firma indisleri aynı kalır.
import inspect, textwrap
for _ad in ("_adaptation_loop", "_fulfill", "_fulfill_manual"):
    _src = textwrap.dedent(inspect.getsource(getattr(C.CollaborationController, _ad)))
    _n = _src.count("in self.network.factories:")
    assert _n == 1, (_ad, _n)
    _src = _src.replace("in self.network.factories:", "in _fs(self.network):")
    _ns = {}
    exec(compile(_src, f"<{_ad}>", "exec"), {**C.__dict__, "_fs": _fs}, _ns)
    setattr(C.CollaborationController, _ad, _ns[_ad])

def _step(self, actions):
    if TERS["on"] and self.can_act():
        for i in reversed(range(len(self.agents))):
            self.network.collaboration.adapt_firm(i, self._act[int(actions[self.agents[i]])])
        # Bekleme eylemi, aynı isteğin ikinci kez açılmasını önler.
        actions = {a: 0 for a in self.agents}
    return _orig_step(self, actions)
PZ.IsnParallelEnv.step = _step

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--senaryolar", default="det,emp,partial,poisson,full,hard1,hard2,hard3")
    a = ap.parse_args()
    import run_campaign as RC
    spec = RC.load_spec(str(ROOT / "configs/campaign/g10.yaml"))
    seeds = spec["eval_seeds"][: a.n]
    out = {"kaynak": "configs/campaign/g10.yaml", "n": len(seeds), "senaryolar": {}}
    for key in a.senaryolar.split(","):
        sc = next(s for s in spec["scenarios"] if s["key"] == key)
        cfg = RC.scenario_config(spec, sc)
        ss = seeds if sc["stochasticity"] != "deterministic" else seeds[:1]
        r = {}
        for pol in ("B1_kural", "B2_greedy_substitute"):
            fn, manual = RC._ref_policy(pol)
            d = {}
            for ters in (False, True):
                TERS["on"] = ters
                rows = []
                for s in ss:
                    ep = RC._episode_parallel(cfg, fn, int(s), "local", manual)
                    rows.append((ep["cost"], ep["df"], ep["sub_units"]))
                d["ters" if ters else "olagan"] = np.array(rows)
            TERS["on"] = False
            o, t = d["olagan"], d["ters"]
            fark = t[:, 0] - o[:, 0]
            r[pol] = {"maliyet_olagan": float(o[:, 0].mean()), "maliyet_ters": float(t[:, 0].mean()),
                      "fark_ort": float(fark.mean()), "fark_mutlak_max": float(np.abs(fark).max()),
                      "farkli_tohum": int(np.count_nonzero(np.abs(fark) > 1e-9)),
                      "df_olagan": float(o[:, 1].mean()), "df_ters": float(t[:, 1].mean()),
                      "ikame_olagan": float(o[:, 2].mean()), "ikame_ters": float(t[:, 2].mean())}
            print(key, pol, r[pol], flush=True)
        out["senaryolar"][key] = {"tohum": len(ss), **r}
    rep = ROOT / "data/reports"; rep.mkdir(parents=True, exist_ok=True)
    (rep / "istek_sirasi_etkisi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# İstek sırasının etkisi (g10, {out['n']} değerlendirme tohumu)", "",
         "| Senaryo | Politika | Maliyet (olağan) | Maliyet (ters) | Ortalama fark | En büyük \\|fark\\| | Maliyetin değiştiği tohum sayısı / Toplam |",
         "|---|---|---|---|---|---|---|"]
    for k, v in out["senaryolar"].items():
        for pol in ("B1_kural", "B2_greedy_substitute"):
            x = v[pol]
            L.append(f"| {k} | {pol} | {x['maliyet_olagan']:.2f} | {x['maliyet_ters']:.2f} | {x['fark_ort']:.3f} | {x['fark_mutlak_max']:.2f} | {x['farkli_tohum']}/{v['tohum']} |")
    (rep / "istek_sirasi_etkisi.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
