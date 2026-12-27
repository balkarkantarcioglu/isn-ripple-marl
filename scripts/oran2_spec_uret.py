"""Seçilen öğrenme oranı 0,001'den farklıysa yeni eğitimler için deney tanımını oluşturur.
Eğitim tohumları 100 ile 129, değerlendirme tohumları 700000 ile 700299 arasındadır."""

import copy, json, pathlib
import pandas as pd, yaml
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

R = pathlib.Path(__file__).resolve().parents[1]
K = R / "configs" / "campaign"
s = yaml.safe_load((K / "oran.yaml").read_text(encoding="utf-8"))
g = yaml.safe_load((K / "g11.yaml").read_text(encoding="utf-8"))
d = pd.concat([pd.read_parquet(f, columns=["scenario", "policy", "train_seed", "eval_seed", "cost"])
               for f in sorted((R / "data/campaign/oran/eval").glob("*/*.parquet"))], ignore_index=True)
m = d.groupby(["scenario", "policy", "train_seed"]).cost.mean().reset_index()
m[["yontem", "oran"]] = m.policy.str.split("__lr", expand=True)
assert (m.groupby(["scenario", "policy"]).size() == 10).all() and m.policy.nunique() == 16 and m.scenario.nunique() == 8
o = m.groupby(["scenario", "yontem", "oran"]).cost.agg(["mean", "median", "min", "max", "std"]).reset_index()
secim, rl, sen = {}, {}, {c["key"]: c for c in s["scenarios"]}
taban = {p["name"]: p for p in g["rl_policies"]}
yeni = []
for k, c in sen.items():
    c = copy.deepcopy(c); c["policies"] = []; c["train_n"] = 30
    c["exact"] = [] if k == "full" else ["dp_rl"]  # Tam rassallıkta kısıtlı DP tanımlı değildir.
    for y in ["B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde"]:
        t = o[(o.scenario == k) & (o.yontem == y)].set_index("oran")
        b = t["mean"].idxmin()
        secim.setdefault(k, {})[y] = {"secilen": b, "oranlar": {a: {n: round(float(v), 2) for n, v in t.loc[a].items() if n in ("mean", "median", "min", "max", "std")} for a in t.index}}
        if b != "1e-3":
            ad = f"{y}__lr{b}"
            rl[ad] = dict(copy.deepcopy(taban[y]), name=ad, hp={"learning_rate": float(b)})
            c["policies"].append(ad)
    yeni.append(c)
s.update(name="oran2", out_root="data/campaign/oran2", reference_policies=g["reference_policies"],
         train_seeds={"start": 100, "n": 30}, eval_seeds={"start": 700000, "n": 300},
         rl_policies=list(rl.values()), scenarios=yeni)
(K / "oran2.yaml").write_text("# Bu deney dosyasını `scripts/oran2_spec_uret.py` üretir.\n" + yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf-8")
out = R / "data/reports/oran"; out.mkdir(parents=True, exist_ok=True)
(out / "secim.json").write_text(json.dumps(secim, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in secim.items():
    print(k, {y: (x["secilen"], x["oranlar"][x["secilen"]]["mean"], x["oranlar"]["1e-3"]["mean"]) for y, x in v.items()})
print("Yeniden eğitim yapılacak hücre sayısı:", sum(len(c["policies"]) for c in yeni))
