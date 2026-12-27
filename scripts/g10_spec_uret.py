"""`g10` deneyinin senaryolarını ve eğitim ayarlarını YAML dosyasına yazar.
İkame birimleri ayrı stokta tutulur ve paylaşılamaz. Ürün stoku hedef düzeye tamamlanır.
Eğitim süresini ortam günü cinsinden eşitlemek için dağıtık yöntemlerde adım sayısını ajan sayısıyla çarpar."""

from __future__ import annotations

import copy
import pathlib

import yaml
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = pathlib.Path(__file__).resolve().parents[1]
G9 = yaml.safe_load((ROOT / "configs/campaign/g9.yaml").read_text(encoding="utf-8"))
GUN = 200_000                      # Eğitim süresi ortam günü cinsindendir.
N_AJAN = 3
ANA = ["B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde", "IPPO_ctrl"]
DOGRULAMA = {"start": 600_000, "n": 100}
HP = [("lr1e-4", {"learning_rate": 1e-4}), ("lr3e-4", {}), ("lr1e-3", {"learning_rate": 1e-3}),
      ("lr1e-4_ent01", {"learning_rate": 1e-4, "ent_coef": 0.01}), ("lr3e-4_ent01", {"ent_coef": 0.01}),
      ("lr1e-3_ent01", {"learning_rate": 1e-3, "ent_coef": 0.01}), ("parti256", {"batch_size": 256}),
      ("tur5", {"n_epochs": 5}), ("ag32", {"ag": 32}), ("ag128", {"ag": 128}), ("iskontosuz", {"gamma": 1.0})]


def _ogrenen(ad: str, carpan: int = 1) -> dict:
    temel = {"B4_central": {"algo": "b4", "info_sharing": "local"},
             "IPPO_local": {"algo": "ippo", "info_sharing": "local"},
             "IPPO_shared": {"algo": "ippo", "info_sharing": "shared"},
             "MAPPO_ctde": {"algo": "mappo", "info_sharing": "local"},
             "IPPO_ctrl": {"algo": "ippo_ctde", "info_sharing": "local"}}[ad]
    adim = GUN * carpan * (1 if temel["algo"] == "b4" else N_AJAN)
    return {"name": ad, **temel, "timesteps": adim}


def main() -> None:
    s = {k: copy.deepcopy(v) for k, v in G9.items() if k not in ("scenarios", "rl_policies", "shift")}
    s["name"] = "g10"
    s["out_root"] = "data/campaign/g10"
    s["config_overrides"] = {**(G9.get("config_overrides") or {}),
                             "envanter.ikame_stogu": "ayri", "uretim.p_yenileme": "hedefe_tamamla"}
    s["ctde_guncelleme"] = "sb3"
    s["dp_cap_inv"], s["dp_cap_order"] = 14, 6
    s["timesteps"] = GUN * N_AJAN
    pols = [_ogrenen(a) for a in ANA]
    pols += [{**_ogrenen(a, 2), "name": f"{a}_2x"} for a in ANA]
    pols += [{**_ogrenen(a), "name": f"{a}__{tag}", "hp": h} for a in ANA for tag, h in HP]
    s["rl_policies"] = pols
    sc_list = []
    for sc in G9["scenarios"]:
        sc = copy.deepcopy(sc)
        sc.pop("train_n", None)
        sc["policies"] = list(ANA)
        sc_list.append(sc)
    emp = next(x for x in G9["scenarios"] if x["key"] == "emp")
    hard2 = next(x for x in G9["scenarios"] if x["key"] == "hard2")
    for kaynak in (emp, hard2):
        sc = copy.deepcopy(kaynak)
        sc.update({"key": f"{kaynak['key']}_2x", "phase": 8, "train_n": 30, "exact": [],
                   "policies": [f"{a}_2x" for a in ANA], "reference_policies": [],
                   "label": f"{kaynak.get('label', kaynak['key'])}, iki kat eğitim bütçesi"})
        sc.pop("exact_joint", None)
        sc_list.append(sc)
    for i, p in enumerate([2.0, 10.0, 20.0]):
        sc = copy.deepcopy(emp)
        sc.update({"key": f"p{int(p)}", "phase": 9, "train_n": 30, "exact": ["dp_rl"], "policies": list(ANA),
                   "label": f"Kayıp satış cezası p={p:g} (ampirik)",
                   "overrides": {**(emp.get("overrides") or {}), "maliyet.cost_lost_sale_per_unit": p}})
        sc_list.append(sc)
    sc = copy.deepcopy(emp)
    sc.update({"key": "emp_hp", "phase": 10, "train_n": 10, "exact": [], "eval_seeds": DOGRULAMA,
               "policies": [f"{a}__{t}" for a in ANA for t, _ in HP], "reference_policies": [],
               "label": "Hiperparametre araması (doğrulama kümesi)"})
    sc_list.append(sc)
    s["scenarios"] = sc_list
    sh = copy.deepcopy(G9["shift"])
    sh["eval_seeds"] = {"start": 0, "n": 300}
    s["shift"] = sh
    f = ROOT / "configs/campaign/g10.yaml"
    f.write_text("# Bu deney dosyasını `scripts/g10_spec_uret.py` üretir.\n"
                 + yaml.safe_dump(s, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
    print("Yazıldı:", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
