"""Ortak kısıtlı DP'de diğer firmaların durumuna göre değişen kararları gösterir.
Aynı gün, kalan kapasite ve firma durumunda hem bekleme hem ikame kararı verilen örnekleri arar."""

import collections, json, pathlib, sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R)]
from experiments.sinirli_kapasite import _spec_cfg  # noqa: E402
from isn_ripple.baselines.b3_oracle_env import demand_stream  # noqa: E402
from isn_ripple.baselines.dp_joint import _joint_day, _lookup_action, solve_dp_rl_joint  # noqa: E402
from isn_ripple.baselines.dp_rl_space import SUBSTITUTE, _apply_action  # noqa: E402

spec0, cfg = _spec_cfg("hard2")
seeds = list(range(700000, 700300))
res = solve_dp_rl_joint(cfg)
spec, ph, n, cap, per = res.spec, res.spec.ph, res.n_firms, res.budget, res.period
L = ph.lt_ff; order = set(ph.order_days)
G = collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); mal = []
for s in seeds:
    dem = demand_stream(cfg, s)
    firms = tuple((ph.init, ph.init, (0, 0), tuple([0] * L)) for _ in range(n)); b = cap; tot = 0.0
    for t in range(ph.T):
        acts = _lookup_action(res, t, b, firms); ext = []
        for i, ((m1, p, sup, col), ac) in enumerate(zip(firms, acts)):
            if spec.rl_can_act(t) and _apply_action(spec, t, m1, col, SUBSTITUTE) != tuple(col) + (0,):
                G[(t, int(b), i, firms[i])]["ikame" if ac == SUBSTITUTE else "bekle"][tuple(firms[j] for j in range(n) if j != i)] += 1
            ext.append((m1, p, sup, _apply_action(spec, t, m1, col, ac)))
        qs = tuple(int(dem.get((i, t), 0)) if t in order else 0 for i in range(n))
        firms, b, c, _sh, _d = _joint_day(spec, t, tuple(ext), b, qs, per, cap); tot += c
    mal.append(tot)
cik = []
for (t, b, i, own), d in G.items():
    if len(d) == 2:
        cik.append({"gun": t, "kalan": b, "firma": i + 1, "kendi": own, "n": sum(sum(x.values()) for x in d.values()),
                    **{k: [[o, m] for o, m in v.most_common(6)] for k, v in d.items()}})
cik.sort(key=lambda x: -x["n"])
(R / "data/reports/g11t/ortak_karar_ornegi.json").write_text(json.dumps(
    {"uretici": "scripts/g11t_ortak_karar_ornegi.py", "senaryo": "hard2", "durum": "(malzeme, ürün, tedarik yolda, iş birliği yolda [1..4 gün sonra varan])",
     "maliyet_ort": sum(mal) / len(mal), "grup": len(cik), "ornekler": cik[:60]}, ensure_ascii=False, indent=1), encoding="utf-8")
bos = (0, 0); yok = (0, 0, 0, 0)
orn = {}
for urun in range(0, 5):
    f = ((0, urun, bos, yok), (0, 0, bos, (0, 4, 0, 0)), (0, 2, bos, yok))
    try:
        orn[urun] = [["bekle", "ikame"][int(x == SUBSTITUTE)] for x in _lookup_action(res, 96, 0, f)]
    except Exception as e:
        orn[urun] = repr(e)
q = R / "data/reports/g11t/ortak_karar_ornegi.json"; J = json.loads(q.read_text(encoding="utf-8"))
J["ornek_96"] = {"aciklama": "birinci firmanın ürün stoku değiştikçe üç firmanın kararı", "kararlar": orn}
q.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8"); print(orn)
print(sum(mal) / len(mal), len(cik))
for x in cik[:12]:
    print(x["gun"], "kalan", x["kalan"], "F", x["firma"], x["kendi"], "n", x["n"], "\n  Bekle", x["bekle"][:3], "\n  İkame", x["ikame"][:3])
