# Deneyler

Bu dosyada deneylerin hangi senaryolarda yapıldığı ve nasıl yeniden çalıştırılacağı anlatılmaktadır. Politikaların ve senaryoların kodda kısa adları vardır, sonuç dosyaları okunurken bu adlara ihtiyaç duyulur.

## Politikalar

| Tezdeki ad | Koddaki ad |
|---|---|
| Müdahalesiz politika | `B0_noop` |
| Paylaşım öncelikli kural | `B1_kural` |
| Koşulsuz ikame | `B2_greedy_substitute` |
| Ertelemeli ikame | `B5_esik_ikame` |
| Merkezi ajan | `B4_central` |
| IPPO-yerel | `IPPO_local` |
| IPPO-paylaşımlı | `IPPO_shared` |
| IPPO-denetim | `IPPO_ctrl` |
| MAPPO | `MAPPO_ctde` |
| Kısıtlı DP ve ortak kısıtlı DP | `dp_rl` |
| Serbest DP | `dp_serbest_o`, gün içi olay sırası farklı olan sürümü `dp_serbest` |
| Geleceği bilen planlayıcı | `oracle` |

Sonuç dosyalarında `B6_esik_hiyerarsi` adlı bir politika daha görülür. Bu, paylaşım öncelikli kuralın bir eşikle ertelenmiş halidir.

## Senaryolar

| Senaryo | Koddaki ad |
|---|---|
| Ana senaryo, sipariş 1, 2 ya da 3 birim | `emp` |
| Deterministik senaryo | `det` |
| Ortak ikame kapasitesi, 3 günde toplam 1, 2 ya da 3 birim | `hard1`, `hard2`, `hard3` |
| Kısmi karşılama | `partial` |
| Poisson talep | `poisson` |
| Tam rassallık | `full` |
| Uyum süresi 14 ve 28 gün | `tta14`, `tta28`, deterministik halleri `det_tta14`, `det_tta28` |
| Yaşayabilirlik ağırlığı 0, 2, 4, 6 ve 12 | `lam0`, `lam2`, `lam4`, `lam6`, `lam12` |
| Kayıp satış cezası 2, 10 ve 20 | `p2`, `p10`, `p20` |
| Eğitimde görülmeyen koşullar | `shift_k{k}_d{gün}` |

## Deney tanımları

Her deneyin ayarları `configs/campaign/` klasöründeki bir dosyada yazılıdır. Modellerin eğitimi ile değerlendirilmesi ayrı dosyalarda tanımlanmıştır.

| Dosya | İçerik |
|---|---|
| `g11.yaml` | Tezde kullanılan modellerin eğitimi |
| `g11b.yaml` | Ortak kapasiteyi ayrıntılı gözlemleyen ajanların eğitimi |
| `g11t.yaml` | `g11` modellerinin değerlendirilmesi, kurallar ve kesin çözümler. Tezin sonuçları buradan gelir |
| `g11bt.yaml` | `g11b` modellerinin değerlendirilmesi |
| `g11v.yaml` | `g11` modellerinin doğrulama kümesinde değerlendirilmesi |
| `g10.yaml` | Varsayılan öğrenme oranıyla ilk eğitimler ve hiperparametre araması |
| `g10_700.yaml` | `g10` tanımının ikinci değerlendirme kümesindeki hali, tek tek ölçüm yapan programlar kullanır |
| `oran.yaml`, `oran2.yaml` | Senaryolara göre öğrenme oranı araması ve seçilen oranlarla eğitim |
| `g7.yaml`, `g8.yaml`, `g9.yaml` | Önceki aşamaların tanımları, testlerde ve birkaç ölçüm programında kullanılır |

## Tohumlar

Bütün politikalar aynı siparişlerle karşılaşır. Bunun için her talep gerçekleşmesi sabit bir tohumla üretilmektedir. Seçim yapılan gerçekleşmeler ile sonuçların hesaplandığı gerçekleşmeler birbirinden ayrı tutulmuştur.

| Küme | Tohumlar | Kullanıldığı yer |
|---|---|---|
| Birinci değerlendirme | 0-299 | Öğrenme oranı karşılaştırması |
| Eşik seçimi | 500000-500099 | Ertelemeli ikamenin eşiği |
| Doğrulama | 600000-600099 | Hiperparametre ve model seçimi |
| İkinci değerlendirme | 700000-700299 | Tezin sonuçları |

## Deneyleri çalıştırmak

Önce modeller eğitilir. Eğitimler saatler sürer, yarıda kalırsa aynı komutla kaldığı yerden devam eder.

```bash
uv run python experiments/run_campaign.py run configs/campaign/g11.yaml --workers 12
uv run python experiments/run_campaign.py run configs/campaign/g11b.yaml --workers 12
```

Eğitim bitince `data/campaign/g11/` altındaki `ckpt` ve `train` klasörleri `g11t` ve `g11v` klasörlerine, `g11b` altındakiler de `g11bt` klasörüne kopyalanır. Ardından modeller değerlendirilir ve sonuçlar tek dosyada toplanır. Aşağıdaki komutlar `g11t` içindir, `g11bt` ve `g11v` için de aynıları çalıştırılır.

```bash
uv run python experiments/run_campaign.py run configs/campaign/g11t.yaml --workers 12
uv run python experiments/run_campaign.py collect configs/campaign/g11t.yaml
```

Varsayılan öğrenme oranıyla yapılan ilk eğitimler ve hiperparametre araması `g10.yaml` ile, senaryolara göre öğrenme oranı araması `oran.yaml` ve `oran2.yaml` ile çalıştırılır.

Aynı bilgisayar ortamında aynı tohumlar aynı sonucu verir. Eğitimlerde tek iş parçacığı kullanılmıştır (`torch_threads: 1`), bu sayı değiştirilirse sonuçlarda küçük farklar görülebilir.

Kodun tezdeki değerleri verip vermediğini görmek için aşağıdaki program çalıştırılabilir. Program testleri, replikasyonu ve kesin çözümleri birlikte denetler.

```bash
uv run python scripts/verify_thesis_package.py
```

## Sonuçlar

Her modelin her talep gerçekleşmesindeki maliyeti `summary.parquet` dosyalarındadır. Bu dosyalardan hesaplanan ortalamalar, güven aralıkları ve farklar `data/reports/g11t/bolum4_veri.json` dosyasında hazır bulunmaktadır.

| Dosya | İçerik |
|---|---|
| `data/campaign/g11t/summary.parquet` | Ajanların değerlendirilmesi, kurallar ve kesin çözümler |
| `data/campaign/g11bt/summary.parquet` | Ortak kapasiteyi ayrıntılı gözlemleyen ajanlar |
| `data/campaign/g11v/summary.parquet` | Doğrulama kümesi |
| `data/campaign/g10/summary.parquet` | Ana senaryoda ilk eğitimler, iki kat eğitim ve hiperparametre araması (yalnız gereken satır ve sütunlar) |

Eğitilmiş modeller, eğitim kayıtları ve günlük kayıtlar çok yer kapladığı için depoda yoktur. İstek üzerine paylaşılmaktadır, yukarıdaki komutlarla yeniden de üretilebilir. Aşağıdaki programlar bu kayıtları okuduğundan, kayıtlar olmadan çalıştırılmamalıdır. Bunlardan `g11_stok_olcumleri.py` ve `g11t_secilen_esikler.py`, kayıt bulamadığında `data/reports/` altındaki hazır sonucun üzerine eksik bir dosya yazar.

- `scripts/g11_stok_olcumleri.py`, `scripts/g11t_secilen_esikler.py`, `scripts/g11_uyum_ayni_yorunge.py`, `scripts/g11_esli_ornek.py`
- `scripts/g11_egitim_sureleri.py`, `scripts/g10_iki_kat_ozet.py`, `scripts/g11t_kayma_stok.py`, `scripts/g11t_paylasim_payi.py`
- `scripts/oran2_spec_uret.py`, `scripts/oran_analiz.py`
- `experiments/istek_gunu.py`, `experiments/uyum_siniflari.py`, `experiments/bos_istek.py`, `experiments/ag_egitim_boyutlari.py`, `experiments/sure_raporu.py`
