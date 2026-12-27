# Yaşayabilirlik ağırlığı için λ eşiği (günlük karar aralığı)

Yapılandırma dosyası `baseline_daily.yaml`. Deterministik senaryoda maliyet, pekiştirmeli öğrenme politikalarının değerlendirmesinde olduğu gibi ortamda hesaplanır. `tests/test_lambda_threshold.py` kayıtlı değerleri denetler. Eşik yalnızca bu karar aralığında geçerlidir.

| λ | Müdahalesiz politika | Koşulsuz ikame | Düşük maliyetli politika |
|--:|--:|--:|---|
| 0 | 1626.0 | 2364.0 | Müdahalesiz politika |
| 1 | 1752.0 | 2364.0 | Müdahalesiz politika |
| 2 | 1878.0 | 2364.0 | Müdahalesiz politika |
| 3 | 2004.0 | 2364.0 | Müdahalesiz politika |
| 4 | 2130.0 | 2364.0 | Müdahalesiz politika |
| 5 | 2256.0 | 2364.0 | Müdahalesiz politika |
| 6 | 2382.0 | 2364.0 | **Koşulsuz ikame** |
| 7 | 2508.0 | 2364.0 | **Koşulsuz ikame** |
| 8 | 2634.0 | 2364.0 | **Koşulsuz ikame** |
| 9 | 2760.0 | 2364.0 | **Koşulsuz ikame** |
| 10 | 2886.0 | 2364.0 | **Koşulsuz ikame** |

Müdahalesiz politikanın maliyeti **1626.0 + 126.0 × λ** doğrusuyla hesaplanır. Koşulsuz ikamenin maliyeti λ'dan bağımsızdır (**2364.0**). Bu politikada hiçbir firma karar adımı sonunda stoksuz kalmaz.
**Kesişim λ\* = 5.86. Tam sayılar için eşik λ ≥ 6.** Seçilen λ = 8 eşiğin üzerindedir.

Maliyetler eşitse son sütunda müdahalesiz politika gösterilir.
