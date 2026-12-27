"""Aynı tohumlarla yürütülen replikasyonlarda politika farklarını sınar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceInterval:
    """Nokta tahminini ve güven aralığının sınırlarını tutar."""

    point: float
    low: float
    high: float
    confidence: float = 0.95

    def __repr__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}] ({self.confidence:.0%})"


@dataclass(frozen=True)
class Comparison:
    """İki politikanın eşleştirilmiş karşılaştırma sonuçlarını tutar."""

    name_a: str
    name_b: str
    mean_a: float
    mean_b: float
    diff_ci: ConfidenceInterval
    wilcoxon_p: float
    cohens_dz: float
    higher_is_better: bool
    n: int

    @property
    def better(self) -> str:
        """Ölçünün yönüne göre ortalamada daha iyi sonuç veren politikayı belirler."""
        if np.isclose(self.mean_a, self.mean_b):
            return "≈"
        a_wins = (self.mean_a > self.mean_b) == self.higher_is_better
        return self.name_a if a_wins else self.name_b


def _as_1d(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("Veri dizisi boş.")
    return arr


def bootstrap_ci(
    x,
    statistic=np.mean,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ConfidenceInterval:
    """Yeniden örnekleme dağılımının yüzdeliklerinden güven aralığını hesaplar."""
    arr = _as_1d(x)
    n = arr.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    resamples = arr[idx]
    try:
        boot = np.asarray(statistic(resamples, axis=1), dtype=float)
    except TypeError:
        boot = np.array([float(statistic(row)) for row in resamples])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    point = float(statistic(arr))
    return ConfidenceInterval(point=point, low=float(low), high=float(high), confidence=confidence)


def paired_diff_bootstrap_ci(
    a,
    b,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ConfidenceInterval:
    """Eşleştirilmiş farkların ortalaması için yeniden örneklemeyle güven aralığı hesaplar."""
    x, y = _as_1d(a), _as_1d(b)
    if x.size != y.size:
        raise ValueError(f"Eşleştirilen diziler aynı uzunlukta olmalı: {x.size} != {y.size}")
    diff = x - y
    return bootstrap_ci(diff, statistic=np.mean, n_boot=n_boot, confidence=confidence, seed=seed)


def paired_wilcoxon(a, b, alternative: str = "two-sided") -> dict:
    """Eşleştirilmiş farklara Wilcoxon işaretli sıralar testini uygular."""
    x, y = _as_1d(a), _as_1d(b)
    if x.size != y.size:
        raise ValueError(f"Eşleştirilen diziler aynı uzunlukta olmalı: {x.size} != {y.size}")
    diff = x - y
    n_nonzero = int(np.count_nonzero(diff))
    if n_nonzero == 0:
        return {"statistic": 0.0, "p": 1.0, "n": int(x.size), "n_nonzero": 0}
    try:
        from scipy.stats import wilcoxon
    except ImportError as e:  # pragma: no cover - ortama bağlı
        raise ImportError(
            "paired_wilcoxon scipy paketini gerektirir. Kurulum komutu: uv sync --extra rl --extra analysis --extra dev"
        ) from e
    res = wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p": float(res.pvalue),
        "n": int(x.size),
        "n_nonzero": n_nonzero,
    }


def cohens_d(a, b, paired: bool = True, hedges: bool = True) -> float:
    """Cohen’in d etki büyüklüğünü hesaplar. Pozitif değer ilk ortalamanın daha büyük olduğunu gösterir."""
    x, y = _as_1d(a), _as_1d(b)
    if paired:
        if x.size != y.size:
            raise ValueError(f"Eşli verilerde Cohen’in d değerini hesaplamak için diziler aynı uzunlukta olmalı: {x.size} != {y.size}")
        diff = x - y
        sd = diff.std(ddof=1) if diff.size > 1 else 0.0
        mean = diff.mean()
        if sd == 0:
            return 0.0 if mean == 0 else float(np.sign(mean) * np.inf)
        return float(mean / sd)
    na, nb = x.size, y.size
    if na < 2 or nb < 2:
        raise ValueError("Bağımsız gruplarda Cohen’in d değerini hesaplamak için her grupta en az 2 gözlem olmalı.")
    pooled_var = ((na - 1) * x.var(ddof=1) + (nb - 1) * y.var(ddof=1)) / (na + nb - 2)
    sd = np.sqrt(pooled_var)
    mean = x.mean() - y.mean()
    if sd == 0:
        return 0.0 if mean == 0 else float(np.sign(mean) * np.inf)
    d = float(mean / sd)
    if hedges:
        d *= 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    return d


def holm_bonferroni(pvals, alpha: float = 0.05) -> dict:
    """Çoklu karşılaştırmalarda p değerlerini Holm yöntemiyle düzeltir."""
    p = np.asarray(pvals, dtype=float).ravel()
    m = p.size
    if m == 0:
        return {"adjusted": np.array([]), "reject": np.array([], dtype=bool), "alpha": alpha}
    order = np.argsort(p, kind="stable")
    p_sorted = p[order]
    adj_sorted = np.empty(m, dtype=float)
    running = 0.0
    for k in range(m):
        val = (m - k) * p_sorted[k]
        running = max(running, val)
        adj_sorted[k] = min(running, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    reject = adjusted <= alpha
    return {"adjusted": adjusted, "reject": reject, "alpha": alpha}


def compare(
    a,
    b,
    higher_is_better: bool = True,
    name_a: str = "A",
    name_b: str = "B",
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Comparison:
    """Ortalama farkın güven aralığını, Wilcoxon testini ve etki büyüklüğünü birlikte raporlar."""
    x, y = _as_1d(a), _as_1d(b)
    diff_ci = paired_diff_bootstrap_ci(x, y, n_boot=n_boot, confidence=confidence, seed=seed)
    try:
        w = paired_wilcoxon(x, y)
        wp = w["p"]
    except ImportError:
        wp = float("nan")
    return Comparison(
        name_a=name_a,
        name_b=name_b,
        mean_a=float(x.mean()),
        mean_b=float(y.mean()),
        diff_ci=diff_ci,
        wilcoxon_p=wp,
        cohens_dz=cohens_d(x, y, paired=True),
        higher_is_better=higher_is_better,
        n=int(x.size),
    )
