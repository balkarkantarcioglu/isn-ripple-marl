"""Sınırlı ikame kapasitesinde IPPO modellerinin gözlem ayarlarını oluşturur.
Teslim süresi dört gün, kapasite dönemi üç gündür. Kapasite varışta kullanılır.
Gözlem, varış döneminde kullanılabilecek kapasiteyi ve varış gününün dönem içindeki yerini de içerir."""

from __future__ import annotations

import pathlib

import yaml
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = pathlib.Path(__file__).resolve().parents[1]
G11 = yaml.safe_load((ROOT / "configs/campaign/g11.yaml").read_text(encoding="utf-8"))
YONTEM = ["IPPO_local", "IPPO_shared", "IPPO_ctrl"]
SENARYO = ["hard1", "hard2", "hard3"]


def main() -> None:
    s = {k: v for k, v in G11.items() if k != "scenarios"}
    s["name"] = "g11b"
    s["out_root"] = "data/campaign/g11b"
    s["config_overrides"] = {**(G11.get("config_overrides") or {}), "gozlem.butce_varis": True}
    s["rl_policies"] = [p for p in G11["rl_policies"] if p["name"] in YONTEM]
    s.pop("shift", None)
    sc_list = []
    for sc in G11["scenarios"]:
        if sc["key"] in SENARYO:
            sc = dict(sc)
            sc["policies"] = list(YONTEM)
            sc_list.append(sc)
    s["scenarios"] = sc_list
    out = ROOT / "configs/campaign/g11b.yaml"
    out.write_text("# Bu deney dosyasını `scripts/g11b_spec_uret.py` üretir.\n"
                   + yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(out, len(sc_list), "senaryo,", len(s["rl_policies"]), "yöntem")


if __name__ == "__main__":
    main()
