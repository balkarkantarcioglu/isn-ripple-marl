"""Ivanov'un (2026) deneyini kesinti olmadan, kesintiyle ve farklı uyum sürelerinde iş birliğiyle çalıştırır."""

from __future__ import annotations

import pathlib
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import yaml  # noqa: E402

from isn_ripple.simulation.env import IsnSimulation  # noqa: E402

CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml"


def _run(config, **kwargs) -> dict:
    return IsnSimulation(config, seed=42, **kwargs).run()


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    print("=" * 66)
    print("Ivanov'un (2026) deneyi. DF, zamanında karşılanan sipariş sayısıdır.")
    print("=" * 66)

    base_ok = _run(config, disrupt_active=False, collaboration_active=False)
    base_dis = _run(config, disrupt_active=True, collaboration_active=False)
    print(f"{'Kesinti yok':<34} DF={base_ok['demand_fulfillment']:>3}  kayıp={base_ok['lost_sales']:>3}")
    print(f"{'Kesinti var, iş birliği yok':<34} DF={base_dis['demand_fulfillment']:>3}  kayıp={base_dis['lost_sales']:>3}")
    ripple = base_ok["demand_fulfillment"] - base_dis["demand_fulfillment"]
    print(f"{'Kesinti yüzünden azalan sipariş':<34} {ripple:>6}")

    print("-" * 66)
    print("Kesinti var, firmalar paylaşım öncelikli kuralla iş birliği yapıyor")
    for tta in (0, 14, 28):
        r = _run(config, disrupt_active=True, collaboration_active=True, tta=tta)
        saved = r["demand_fulfillment"] - base_dis["demand_fulfillment"]
        print(f"  uyum süresi={tta:>2} gün   DF={r['demand_fulfillment']:>3}  "
              f"kayıp={r['lost_sales']:>3}  (iş birliği olmadan karşılanandan {saved} fazla)")
    print("=" * 66)


if __name__ == "__main__":
    main()
