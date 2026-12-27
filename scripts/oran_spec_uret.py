"""Her senaryoda dört öğrenme oranını karşılaştırmak için deney ayarlarını oluşturur.
Her yöntem ve oran için on eğitim tanımlar. Deterministik senaryolarda farklı tohumlar aynı talebi verir."""

import copy, pathlib, yaml
K = pathlib.Path(__file__).resolve().parents[1] / "configs" / "campaign"
s = yaml.safe_load((K / "g11.yaml").read_text(encoding="utf-8"))
ORAN = {"1e-4": 1e-4, "3e-4": 3e-4, "1e-3": 1e-3, "3e-3": 3e-3}
YONTEM = ["B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde"]
SEN = ["emp", "poisson", "full", "tta14", "tta28", "det", "det_tta14", "det_tta28"]
s.update(name="oran", out_root="data/campaign/oran", reference_policies=[],
         train_seeds={"start": 0, "n": 10}, eval_seeds={"start": 600000, "n": 100})
s.pop("shift", None)
pol = {p["name"]: p for p in s["rl_policies"]}
s["rl_policies"] = [dict(copy.deepcopy(pol[y]), name=f"{y}__lr{a}", hp={"learning_rate": v})
                    for y in YONTEM for a, v in ORAN.items()]
sen = {c["key"]: c for c in s["scenarios"]}
s["scenarios"] = []
for i, k in enumerate(SEN):
    c = copy.deepcopy(sen[k]); c.update(phase=i + 1, exact=[], train_n=10, policies=[p["name"] for p in s["rl_policies"]])
    s["scenarios"].append(c)
(K / "oran.yaml").write_text("# Bu deney dosyasını `scripts/oran_spec_uret.py` üretir.\n" + yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf-8")
