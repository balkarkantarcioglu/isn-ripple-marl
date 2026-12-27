"""Talep miktarını, teslim süresini ve kesinti başlangıcını senaryo ayarlarına göre üretir.
Ayrı rastgele sayı akışları, teslimat sayısındaki değişimin talep dizisini etkilemesini önler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SOURCE_MODES = ("deterministic", "demand_only", "full")

DEMAND_DISTS = ("poisson", "empirical")
RNG_STREAM_MODES = ("tek", "ayri")

MODES = ("deterministic", "demand_only", "empirical", "full")

DEFAULT_DEMAND_PMF: dict[int, float] = {1: 0.7, 2: 0.2, 3: 0.1}

_PMF_SUM_TOL = 1e-6


def parse_demand_pmf(raw: object) -> tuple[np.ndarray, np.ndarray]:
    """Olasılık dağılımını doğrular ve miktarlarla olasılıkları ayrı dizilere aktarır."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "demand_quantity_dist='empirical' için stokastisite.demand_pmf boş olmayan bir "
            f"{{miktar: olasılık}} sözlüğü olmalı; alınan: {raw!r}."
        )
    values: list[int] = []
    probs: list[float] = []
    for key, prob in raw.items():
        try:
            value = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"demand_pmf anahtarları tam sayı sipariş miktarı olmalı; geçersiz anahtar: {key!r}."
            ) from exc
        if int(key) != float(key):
            raise ValueError(f"demand_pmf anahtarları tam sayı olmalı; geçersiz anahtar: {key!r}.")
        if value < 0:
            raise ValueError(f"demand_pmf miktarları negatif olamaz; geçersiz anahtar: {key!r}.")
        prob = float(prob)
        if prob < 0.0:
            raise ValueError(f"demand_pmf olasılıkları negatif olamaz; {value}: {prob}.")
        if value in values:
            raise ValueError(f"demand_pmf'te yinelenen miktar: {value}.")
        values.append(value)
        probs.append(prob)

    total = float(sum(probs))
    if abs(total - 1.0) > _PMF_SUM_TOL:
        raise ValueError(
            f"demand_pmf olasılıklarının toplamı 1 olmalı, toplam = {total!r}. "
            "Olasılıklar kendiliğinden ölçeklenmez."
        )
    if total <= 0.0:
        raise ValueError("demand_pmf'te pozitif olasılık yok.")

    order = np.argsort(np.asarray(values))
    return np.asarray(values, dtype=np.int64)[order], np.asarray(probs, dtype=np.float64)[order]


@dataclass
class StochModel:
    """Senaryonun dağılımlarını ve rastgele sayı üreteçlerini saklar."""

    mode: str
    rng: Optional[np.random.Generator]
    mean_order_size: float
    disrupt_window: float
    lt_shape_k: float
    demand_dist: str = "poisson"
    pmf_values: Optional[np.ndarray] = None
    pmf_probs: Optional[np.ndarray] = None
    scenario: str = field(default="")
    rng_lt: Optional[np.random.Generator] = None
    rng_disr: Optional[np.random.Generator] = None

    def __post_init__(self) -> None:
        if not self.scenario:
            self.scenario = self.mode
        if self.demand_dist == "empirical" and self.mode != "deterministic":
            if self.pmf_values is None or self.pmf_probs is None:
                raise ValueError("demand_dist='empirical' için pmf_values/pmf_probs zorunlu.")
            self._pmf_cdf = np.cumsum(self.pmf_probs)
        else:
            self._pmf_cdf = None

    def order_quantity(self, base: int) -> int:
        """Sipariş miktarını sabit alır veya Poisson ya da ampirik dağılımdan çeker."""
        if self.mode == "deterministic":
            return base
        if self.demand_dist == "empirical":
            u = float(self.rng.random())
            idx = int(np.searchsorted(self._pmf_cdf, u, side="right"))
            idx = min(idx, len(self.pmf_values) - 1)
            return int(self.pmf_values[idx])
        return int(self.rng.poisson(self.mean_order_size))

    @property
    def expected_order_size(self) -> float:
        """Ortalama sipariş miktarını verir. Deterministik kipte bu değer birdir."""
        if self.mode == "deterministic":
            return 1.0
        if self.demand_dist == "empirical":
            return float(np.dot(self.pmf_values, self.pmf_probs))
        return float(self.mean_order_size)

    def lead_time(self, base: float) -> float:
        """Tam stokastik kipte ortalaması temel teslim süresi olan gama dağılımından süre çeker. Diğer kiplerde süre sabittir."""
        if self.mode != "full" or base <= 0:
            return base
        k = self.lt_shape_k
        rng = self.rng_lt if self.rng_lt is not None else self.rng
        return float(rng.gamma(k, base / k))

    def disrupt_start(self, base: float) -> float:
        """Tam stokastik kipte başlangıç gününü verilen aralıktaki düzgün dağılımdan çeker. Diğer kiplerde gün sabittir."""
        if self.mode != "full":
            return base
        w = self.disrupt_window
        rng = self.rng_disr if self.rng_disr is not None else self.rng
        return float(rng.uniform(base - w, base + w))


def build_stoch_model(config: dict, seed: Optional[int]) -> StochModel:
    """Senaryo ayarlarını ve tohumu denetleyerek talep ve teslim süresi modelini kurar."""
    scenario = config.get("stochasticity", "deterministic")
    if scenario not in MODES:
        raise ValueError(
            f"Geçersiz stochasticity='{scenario}'. Beklenen değerlerden biri olmalı: {MODES}."
        )

    st = config.get("stokastisite", {}) or {}

    if scenario == "empirical":
        mode = "demand_only"
        demand_dist = "empirical"
    else:
        mode = scenario
        demand_dist = str(st.get("demand_quantity_dist", "poisson"))

    if demand_dist not in DEMAND_DISTS:
        raise ValueError(
            f"Geçersiz stokastisite.demand_quantity_dist='{demand_dist}'. "
            f"Beklenen değerlerden biri olmalı: {DEMAND_DISTS}."
        )

    if mode == "deterministic":
        return StochModel(mode, rng=None, mean_order_size=0.0, disrupt_window=0.0,
                          lt_shape_k=0.0, demand_dist="poisson", scenario=scenario)

    if mode == "full" and seed is None:
        raise ValueError(
            "stochasticity='full' deterministik değildir; tekrarlanabilirlik için seed "
            "zorunludur (ör. IsnParallelEnv(..., seed=...) veya env.reset(seed=...))."
        )

    pmf_values = pmf_probs = None
    if demand_dist == "empirical":
        pmf_values, pmf_probs = parse_demand_pmf(st.get("demand_pmf", DEFAULT_DEMAND_PMF))

    streams = str(st.get("rng_akislari", "tek"))
    if streams not in RNG_STREAM_MODES:
        raise ValueError(f"stokastisite.rng_akislari {streams!r} geçersiz. Geçerli değerler: {RNG_STREAM_MODES}")
    rng_lt = rng_disr = None
    if streams == "ayri" and mode == "full":
        rng_lt = np.random.default_rng([int(seed), 1])
        rng_disr = np.random.default_rng([int(seed), 2])

    demand_unit = config.get("talep", {}).get("demand_unit", 1)
    return StochModel(
        mode=mode,
        rng=np.random.default_rng(seed),
        mean_order_size=float(st.get("mean_order_size", demand_unit)),
        disrupt_window=float(st.get("disrupt_window_days", 3)),
        lt_shape_k=float(st.get("lt_gamma_shape_k", 4)),
        demand_dist=demand_dist,
        pmf_values=pmf_values,
        pmf_probs=pmf_probs,
        scenario=scenario,
        rng_lt=rng_lt,
        rng_disr=rng_disr,
    )
