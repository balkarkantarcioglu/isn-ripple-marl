"""Eğitilmiş modeller için değerlendirme ve doğrulama ayarlarını oluşturur.
Değerlendirmede `g11t` ve `g11bt` aynı 300 gerçekleşmeyi kullanır.
Doğrulamada `g11v` için ayrı bir kümeden 100 gerçekleşme kullanılır."""

from __future__ import annotations

import copy
import pathlib

import yaml
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = pathlib.Path(__file__).resolve().parents[1]
oku = lambda n: yaml.safe_load((ROOT / f"configs/campaign/{n}.yaml").read_text(encoding="utf-8"))
G10, G11, G11B = oku("g10"), oku("g11"), oku("g11b")
TAZE = {"start": 700000, "n": 300}
DOGRU = {"start": 600000, "n": 100}


def yaz(s: dict, ad: str) -> None:
    out = ROOT / f"configs/campaign/{ad}.yaml"
    out.write_text("# Bu deney dosyasını `scripts/g11t_spec_uret.py` üretir.\n"
                   + yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(out, len(s["scenarios"]), "senaryo", s["eval_seeds"])


def main() -> None:
    g10sc = {sc["key"]: sc for sc in G10["scenarios"]}
    s = copy.deepcopy(G11)
    s["name"], s["out_root"], s["eval_seeds"] = "g11t", "data/campaign/g11t", dict(TAZE)
    if s.get("shift"):
        s["shift"]["eval_seeds"] = dict(TAZE)
    for sc in s["scenarios"]:
        src = g10sc[sc["key"]]
        sc["exact"] = list(src.get("exact") or [])
        if src.get("exact_joint"):
            sc["exact_joint"] = src["exact_joint"]
        sc.pop("eval_seeds", None)
    yaz(s, "g11t")
    s = copy.deepcopy(G11B)
    s["name"], s["out_root"], s["eval_seeds"] = "g11bt", "data/campaign/g11bt", dict(TAZE)
    for sc in s["scenarios"]:
        sc["exact"] = []
        sc.pop("eval_seeds", None)
    yaz(s, "g11bt")
    s = copy.deepcopy(G11)
    s["name"], s["out_root"], s["eval_seeds"] = "g11v", "data/campaign/g11v", dict(DOGRU)
    s.pop("shift", None)
    s["scenarios"] = [sc for sc in s["scenarios"] if sc["key"] in ("emp", "hard1", "hard2", "hard3")]
    for sc in s["scenarios"]:
        sc["exact"] = []
        sc.pop("eval_seeds", None)
    yaz(s, "g11v")


if __name__ == "__main__":
    main()
