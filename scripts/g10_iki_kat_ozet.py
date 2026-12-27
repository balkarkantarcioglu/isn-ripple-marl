"""Standart ve iki kat eğitim bütçesiyle elde edilen maliyetleri karşılaştırır.
Ana senaryo ve iki birimlik ikame kapasitesi için model ortalamalarını özetler."""

from __future__ import annotations
import argparse, json, pathlib, re
import pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

YONTEM = ["B4_central", "IPPO_local", "IPPO_shared", "IPPO_ctrl", "MAPPO_ctde"]


def ozet(klasor: pathlib.Path, ek: str):
    R = {}
    for y in YONTEM:
        dosyalar = sorted(klasor.glob(f"{y}{ek}_s*.parquet"), key=lambda p: int(re.search(r"_s(\d+)\.parquet$", p.name).group(1)))
        if not dosyalar:
            continue
        m = pd.Series([pd.read_parquet(p)["cost"].mean() for p in dosyalar])
        R[y] = {"n_model": int(len(m)), "ort": float(m.mean()), "medyan": float(m.median()), "en_iyi": float(m.min())}
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/campaign/g10/eval")
    ap.add_argument("--out", default="data/reports/g10_iki_kat_ozet.json")
    a = ap.parse_args(); E = pathlib.Path(a.eval)
    R = {}
    for sc in ("emp", "hard2"):
        R[sc] = {"bir_kat": ozet(E / sc, ""), "iki_kat": ozet(E / f"{sc}_2x", "_2x")}
    if not all(d for v in R.values() for d in v.values()):
        sys.exit(f"Değerlendirme kaydı eksik ({E}). Dosya yazılmadı.")
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    for sc, v in R.items():
        for k, d in v.items():
            print(sc, k, {y: round(x["ort"], 1) for y, x in d.items()})


if __name__ == "__main__":
    main()
