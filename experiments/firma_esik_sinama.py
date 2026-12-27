"""Önceden seçilen ortak ve firmaya özgü eşikleri aynı talep gerçekleşmelerinde karşılaştırır.
Eşli maliyet farkının ortalamasını ve standart hatasını hesaplar."""

from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sinirli_kapasite as M  # noqa: E402

SECILEN = {"hard1": [(1, 4, 6), (6, 6, 6)], "hard2": [(1, 2, 4), (2, 2, 2)], "hard3": [(2, 3, 6), (2, 2, 2)]}


def _is(arg):
    sc, ks, seeds = arg
    _, cfg = M._spec_cfg(sc)
    return sc, ks, [(s, M.bolum(cfg, M.esik3(ks), s)["cost"]) for s in seeds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baslangic", type=int, default=700000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--out", default="data/reports/g11t/firma_esik.json")
    a = ap.parse_args()
    seeds = list(range(a.baslangic, a.baslangic + a.n))
    parca = [seeds[i::a.isci * 2] for i in range(a.isci * 2)]
    isler = [(sc, ks, p) for sc, L in SECILEN.items() for ks in L for p in parca]
    with mp.get_context("spawn").Pool(a.isci) as havuz:
        ham = havuz.map(_is, isler, chunksize=1)
    acc: dict = {}
    for sc, ks, rows in ham:
        acc.setdefault((sc, ks), {}).update(dict(rows))
    out = {"uretici": "experiments/firma_esik_sinama.py", "cekilis": [a.baslangic, a.baslangic + a.n - 1],
           "senaryolar": {}}
    for sc, (fo, sim) in SECILEN.items():
        x = np.array([acc[(sc, fo)][s] for s in seeds]); y = np.array([acc[(sc, sim)][s] for s in seeds])
        d = x - y
        out["senaryolar"][sc] = {"firmaya_ozgu": list(fo), "simetrik": list(sim),
                                 "firmaya_ozgu_ort": round(float(x.mean()), 2), "simetrik_ort": round(float(y.mean()), 2),
                                 "fark": round(float(d.mean()), 2), "standart_hata": round(float(d.std(ddof=1) / np.sqrt(len(d))), 2)}
        print(sc, out["senaryolar"][sc])
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
