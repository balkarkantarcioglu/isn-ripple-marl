"""Simülasyon ayarlarını Pydantic ile doğrular."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TopolojiCfg(BaseModel):
    n_firms: int = 3
    n_industries: int = 3
    n_products: int = 3
    n_markets: int = 3
    n_common_suppliers: int = 1
    n_substitute_flows: int = 3
    n_tiers: int = 2

class TalepCfg(BaseModel):
    demand_unit: int = 1
    demand_period_days: int = 3
    demand_distribution: str = 'deterministic'
    total_demand_per_market: int = 40
    total_demand_all_markets: int = 120

class LeadTimeCfg(BaseModel):
    lt_supplier_factory: int = 2
    lt_factory_customer: int = 4
    lt_factory_factory: int = 4
    lt_expected_max: int = 5
    lt_inventory_transfer: int = 0
    lt_production: int = 0

class EnvanterCfg(BaseModel):
    inventory_policy: str = 'order-up-to (s,S)'
    reorder_point_s: int = 2
    target_inventory_S: int = 4
    initial_stock: int = 4
    backorder_allowed: bool = False
    # Kayıtta kalan kayıp siparişler stok konumuna dahil edilir.
    kayip_tedarik: Literal['kayitta_kalir', 'dusulur'] = 'kayitta_kalir'
    toparlanma_kontrolu: bool = False

class UretimCfg(BaseModel):
    capacity_constraint: bool = False
    bom_M1_per_product: int = 1
    sub_rate_M_to_M: float = 1.0
    capacity_boost_factor: float = 1.0
    p_yenileme: Literal['tek_birim', 'sevk_kadar', 'hedefe_tamamla'] = 'tek_birim'
    dogrudan_uretim: Literal['pencerede', 'her_zaman'] = 'pencerede'

class DisrupsiyonCfg(BaseModel):
    disrupt_node: str = 'common_supplier_S0'
    disrupt_start_date: str = '2023-03-05'
    disrupt_start_day: int = 58
    disrupt_recovery_duration: int = 60
    disrupt_type: str = 'full_unavailability'
    disrupt_severity: float = 1.0
    # `gercek` seçilirse uyum süresi kesintinin gerçekleştiği andan başlar.
    pencere_baslangici: Literal['sabit', 'gercek'] = 'sabit'

class TtaCfg(BaseModel):
    tta_immediate: int = 0
    tta_2_weeks: int = 14
    tta_4_weeks: int = 28
    tta_learned: str = 'learned'

class AdaptasyonCfg(BaseModel):
    adapt_priority_1: str = 'share_M1'
    adapt_priority_2: str = 'boost_capacity'
    adapt_priority_3: str = 'produce_substitute'

class SimulasyonCfg(BaseModel):
    sim_start_date: str = '2023-01-06'
    sim_end_date: str = '2023-05-05'
    sim_horizon_days: int = 120
    sim_time_step: int = 1
    sim_replications: int = 1

class MetrikCfg(BaseModel):
    metric_primary: str = 'demand_fulfillment_count'
    baseline_no_disruption: int = 114
    baseline_with_disruption: int = 78
    ripple_loss_baseline: int = 36
    backlog_start_offset: int = 12
    service_level_target: float = 0.95

class MaliyetCfg(BaseModel):
    cost_holding_per_unit_day: float = 1.0
    cost_lost_sale_per_unit: float = 5.0
    cost_substitute_premium: float = 1.2

class KararCfg(BaseModel):
    """Ajanın ve paylaşım öncelikli kuralın karar aralıklarını gün cinsinden belirler.
    Talep döngüsündeki konum gözleme sinüs ve kosinüs değerleriyle eklenebilir."""
    step_days: int = 3
    phase_feature: bool = False
    b1_loop_days: int = 1
    # `gun_basi` seçilirse karar günün olağan olaylarından önce verilir.
    b1_zaman: Literal['gun_sonu', 'gun_basi'] = 'gun_sonu'


class KarsilamaCfg(BaseModel):
    """Siparişin kısmen karşılanıp karşılanamayacağını belirler."""
    mode: Literal['all_or_nothing', 'partial'] = 'all_or_nothing'


class StokastisiteCfg(BaseModel):
    """Talep, teslim süresi ve kesinti başlangıcındaki belirsizliği tanımlar."""
    mean_order_size: float = 1.0
    disrupt_window_days: float = 3.0
    lt_gamma_shape_k: float = 4.0
    demand_quantity_dist: Literal['poisson', 'empirical'] = 'poisson'
    demand_pmf: dict[int, float] = Field(default_factory=lambda: {1: 0.7, 2: 0.2, 3: 0.1})
    rng_akislari: Literal['tek', 'ayri'] = 'tek'

    @model_validator(mode='after')
    def check_demand_pmf(self) -> 'StokastisiteCfg':
        """Ampirik dağılımdaki miktarları ve olasılıkların toplamını denetler."""
        if self.demand_quantity_dist != 'empirical':
            return self
        if not self.demand_pmf:
            raise ValueError("demand_quantity_dist='empirical' için demand_pmf boş olamaz.")
        if any(v < 0 for v in self.demand_pmf):
            raise ValueError('demand_pmf miktarları negatif olamaz')
        if any(p < 0.0 for p in self.demand_pmf.values()):
            raise ValueError('demand_pmf olasılıkları negatif olamaz')
        total = sum(self.demand_pmf.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f'demand_pmf olasılıklarının toplamı 1 olmalı, toplam = {total}')
        return self


class IsnConfig(BaseModel):
    """Replikasyon için simülasyon ayarlarını bir araya getirir."""

    model_config = {"extra": "allow", "populate_by_name": True}

    stochasticity: Literal['deterministic', 'demand_only', 'empirical', 'full'] = 'deterministic'
    stokastisite: StokastisiteCfg = Field(default_factory=StokastisiteCfg)
    topoloji: TopolojiCfg = Field(default_factory=TopolojiCfg)
    talep: TalepCfg = Field(default_factory=TalepCfg)
    lead_time: LeadTimeCfg = Field(default_factory=LeadTimeCfg)
    envanter: EnvanterCfg = Field(default_factory=EnvanterCfg)
    uretim: UretimCfg = Field(default_factory=UretimCfg, alias='üretim')
    disrupsiyon: DisrupsiyonCfg = Field(default_factory=DisrupsiyonCfg)
    tta: TtaCfg = Field(default_factory=TtaCfg)
    adaptasyon: AdaptasyonCfg = Field(default_factory=AdaptasyonCfg)
    simulasyon: SimulasyonCfg = Field(default_factory=SimulasyonCfg, alias='simülasyon')
    metrik: MetrikCfg = Field(default_factory=MetrikCfg)
    maliyet: MaliyetCfg = Field(default_factory=MaliyetCfg)
    karar: KararCfg = Field(default_factory=KararCfg)
    karsilama: KarsilamaCfg = Field(default_factory=KarsilamaCfg)

    @model_validator(mode='after')
    def check_inventory_policy_invariants(self) -> 'IsnConfig':
        e = self.envanter
        if not (e.target_inventory_S > e.reorder_point_s):
            raise ValueError('Hedef stok (target_inventory_S), yeniden sipariş noktasından (reorder_point_s) büyük olmalı.')
        k = self.karar
        if k.step_days < 1:
            raise ValueError('karar.step_days >= 1 olmalı')
        if k.step_days > self.simulasyon.sim_horizon_days:
            raise ValueError('karar.step_days simülasyon süresini aşamaz')
        if k.b1_loop_days < 1:
            raise ValueError('karar.b1_loop_days >= 1 olmalı')
        return self

    @model_validator(mode='after')
    def bind_empirical_shortcut(self) -> 'IsnConfig':
        """Ampirik kipte talep dağılımını da ampirik olarak ayarlar."""
        if self.stochasticity == 'empirical':
            self.stokastisite.demand_quantity_dist = 'empirical'
            StokastisiteCfg.model_validate(self.stokastisite.model_dump())
        return self

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'IsnConfig':
        import yaml as _yaml
        with open(yaml_path, encoding='utf-8') as f:
            raw = _yaml.safe_load(f)
        return cls.model_validate(raw)
