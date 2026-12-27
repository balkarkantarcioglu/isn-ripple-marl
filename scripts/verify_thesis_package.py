"""Testleri çalıştırır ve replikasyon ile kesin çözüm sonuçlarını beklenen değerlerle karşılaştırır.
Depo kökünde `uv run python scripts/verify_thesis_package.py` komutuyla çalıştırılır."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except (AttributeError, ValueError):  # pragma: no cover
    pass

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Türkçe karakterleri korumak için alt süreci UTF-8 kodlamasıyla çalıştırır."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, **kw)


def _fail_detail(r: subprocess.CompletedProcess) -> str:
    """Hata çıktısının son 300 karakterini döndürür. Hata çıktısı boşsa standart çıktıyı kullanır."""
    return ((r.stderr or "").strip() or (r.stdout or "").strip())[-300:]


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    r = _run([sys.executable, "-m", "pytest", "tests/", "-q", "--no-header"])
    if "No module named pytest" in (r.stderr or "") + (r.stdout or ""):
        tail = ("pytest kurulu değil. Kurulum komutunu çalıştırın.\n"
                "uv sync --extra rl --extra analysis --extra dev")
    elif r.returncode == 0 and r.stdout:
        tail = r.stdout.strip().splitlines()[-1]
    else:
        tail = _fail_detail(r)
    results.append(("pytest (tezdeki kayıtlı değerler dahil)", r.returncode == 0, tail))

    r = _run([sys.executable, "experiments/run_replication.py"])
    out = r.stdout or ""
    # Sayısal sonuçları ayıklarken kodlamadan etkilenmemek için yalnızca ASCII karakterleri kullanılır.
    ok = (r.returncode == 0
          and re.search(r"DF=114", out) is not None
          and re.search(r"DF=\s*78", out) is not None)
    results.append(("Tekrarlama deneyinde zamanında karşılanan sipariş sayısı (DF=114/78)", ok, "114/78 doğrulandı" if ok
                    else _fail_detail(r) or "Çıktıda 114/78 değerleri bulunamadı."))

    r = _run([sys.executable, "experiments/run_oracle.py", "--check"])
    ok = r.returncode == 0
    results.append(("Geleceği bilen planlayıcının kayıtlı değerleri 324/603/613,8/718,2", ok,
                    "4/4 değer doğrulandı." if ok else _fail_detail(r)))

    r = _run([sys.executable, "experiments/run_oracle_env.py", "--check"])
    ok = r.returncode == 0
    results.append(("Ortamda çalışan ve geleceği bilen planlayıcının kayıtlı değerleri 612/689,4/689,4/689,4 (günlük hat)", ok,
                    "4/4 değer doğrulandı." if ok else _fail_detail(r)))

    r = _run([sys.executable, "experiments/run_dp.py", "--check"])
    ok = r.returncode == 0 and re.search(r"DP denetimi: OK", r.stdout or "") is not None
    results.append(("Günlük modelde DP ve MILP için kayıtlı değer 689,4, kısıtlı DP için 1718,4", ok,
                    "Kayıtlı değerler doğrulandı." if ok else _fail_detail(r)))

    print("=" * 74)
    print("Tezdeki kayıtlı değerlerin denetimi")
    print("=" * 74)
    hard_fail = False
    for i, (name, ok, detail) in enumerate(results, 1):
        tag = "Geçti" if ok else "Hata"
        if not ok:
            hard_fail = True
        print(f"  [{tag}] {i}. {name}\n         {detail}")
    print("-" * 74)
    if hard_fail:
        print("Bazı sonuçlar tezdeki kayıtlı değerlerle uyuşmuyor. Ayrıntı yukarıdaki satırlardadır.")
        return 1
    print("Kodun ürettiği sonuçlar tezdeki kayıtlı değerlerle tutarlı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
