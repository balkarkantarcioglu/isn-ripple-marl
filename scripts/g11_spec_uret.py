"""`g11` deneyinde beş yöntemin eğitim ayarlarını oluşturur.
Öğrenme oranını 0,001 olarak belirler. İki kat eğitim bütçesi ve hiperparametre araması senaryolarını dışarıda bırakır."""

from __future__ import annotations

import copy
import pathlib

import yaml
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = pathlib.Path(__file__).resolve().parents[1]
G10 = yaml.safe_load((ROOT / "configs/campaign/g10.yaml").read_text(encoding="utf-8"))
ANA = ["B4_central", "IPPO_local", "IPPO_shared", "MAPPO_ctde", "IPPO_ctrl"]
LR = 1e-3
TOHUM = 30


def main() -> None:
    s = {k: copy.deepcopy(v) for k, v in G10.items() if k not in ("scenarios", "rl_policies")}
    s["name"] = "g11"
    s["out_root"] = "data/campaign/g11"
    pols = {p["name"]: p for p in G10["rl_policies"]}
    s["rl_policies"] = []
    for a in ANA:
        p = copy.deepcopy(pols[a])
        p["hp"] = {**(p.get("hp") or {}), "learning_rate": LR}
        s["rl_policies"].append(p)
    sc_list = []
    for sc in G10["scenarios"]:
        if int(sc["phase"]) in (8, 10):
            continue
        sc = copy.deepcopy(sc)
        sc["train_n"] = TOHUM
        sc["exact"] = []
        sc.pop("exact_joint", None)
        sc["policies"] = list(ANA)
        sc_list.append(sc)
    s["scenarios"] = sc_list
    out = ROOT / "configs/campaign/g11.yaml"
    out.write_text("# Bu deney dosyasını `scripts/g11_spec_uret.py` üretir.\n"
                   + yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(out, len(sc_list), "senaryo,", len(s["rl_policies"]), "yöntem, öğrenme oranı", LR, "tohum", TOHUM)


if __name__ == "__main__":
    main()
