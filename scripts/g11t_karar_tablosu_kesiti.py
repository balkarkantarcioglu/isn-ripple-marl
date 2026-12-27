"""Ana senaryoda ve deterministik senaryoda kısıtlı DP ile bekleme ve ikamenin beklenen maliyetlerini karşılaştırır.
Malzeme stoku ve yoldaki miktar sıfırken her ürün stoku ve gün için seçilen eylemi gösterir."""

import json, pathlib, sys
from functools import lru_cache

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "experiments")]
sys.setrecursionlimit(20000)
import olcum_ortak as O
import run_campaign as RC
from isn_ripple.baselines import dp_rl_space as d

def coz(sen):
    sp = O.spec("g10"); sc = next(s for s in sp["scenarios"] if s["key"] == sen)
    res = d.solve_dp_rl_space(RC.scenario_config(sp, sc))
    s, ph = res.spec, res.spec.ph; gunler = set(ph.order_days); pmf = sorted(res.pmf.items())
    def eylem(t, m, p, sup, col, a):
        ext = d._apply_action(s, t, m, col, a)
        if a == d.SUBSTITUTE and (ext == tuple(col) + (0,) or not s.rl_can_act(t)): return None
        top, parca = 0.0, []
        for q, pr in (pmf if t in gunler else [(0, 1.0)]):
            m1, p1, s1, c1, c, _ = d._day_events(s, t, m, p, sup, ext, q)
            w = W(t + 1, m1, p1, s1, c1); top += pr * (c + w)
            parca.append(dict(q=q, olasilik=pr, gunluk=c, sonraki=[m1, p1, list(c1)], W=w))
        return top, parca
    @lru_cache(None)
    def W(t, m, p, sup, col):
        if t >= ph.T: return 0.0
        return min(x[0] for x in (eylem(t, m, p, sup, col, a) for a in (0, 1)) if x)
    w0 = W(0, ph.init, ph.init, (0, 0), (0,) * ph.lt_ff)
    assert abs(3 * w0 - res.total) < 1e-3, (3 * w0, res.total)
    return res, W, eylem

if __name__ == "__main__":
    cikti = {}
    for sen in ("det", "emp"):
        res, W, eylem = coz(sen); print(sen, res.total, res.n_states); k = {}
        for t in range(70, 82):
            for p in range(5):
                b = eylem(t, 0, p, (0, 0), (0,) * 4, 0); i = eylem(t, 0, p, (0, 0), (0,) * 4, 1)
                k[f"{t},{p}"] = dict(bekle=b[0], ikame=i[0], secilen="ikame" if i[0] < b[0] - 1e-12 else "bekle", bekle_ayrinti=b[1], ikame_ayrinti=i[1], ulasilir=(t, 0, p, (0, 0), (0,) * 4) in res.policy)
        cikti[sen] = dict(toplam=res.total, durum=res.n_states, kesit=k)
        for p in range(4, -1, -1): print(p, *[f"{k[f'{t},{p}']['bekle']:.1f}/{k[f'{t},{p}']['ikame']:.1f}{'I' if k[f'{t},{p}']['secilen']=='ikame' else 'b'}{'' if k[f'{t},{p}']['ulasilir'] else '-'}" for t in range(70, 80)])
        for a in ("bekle_ayrinti", "ikame_ayrinti"):
            for h in ("74,2", "75,2", "74,1", "75,1"): print(h, a, k[h][a])
    (R / "data/reports/g11t/karar_tablosu_kesiti.json").write_text(json.dumps(cikti, ensure_ascii=False, indent=1), encoding="utf-8")
