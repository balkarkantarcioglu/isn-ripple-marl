# Yaşayabilirlik ağırlığı için λ eşiği (3 günlük karar aralığı)

Yapılandırma dosyası `baseline.yaml`. Deterministik senaryoda maliyet, pekiştirmeli öğrenme politikalarının değerlendirmesinde olduğu gibi ortamda hesaplanır. `tests/test_lambda_threshold.py` kayıtlı değerleri denetler. Eşik yalnızca bu karar aralığında geçerlidir.

| λ | Müdahalesiz politika | Koşulsuz ikame | Düşük maliyetli politika |
|--:|--:|--:|---|
| 0 | 1734.0 | 2404.8 | Müdahalesiz politika |
| 1 | 1860.0 | 2404.8 | Müdahalesiz politika |
| 2 | 1986.0 | 2404.8 | Müdahalesiz politika |
| 3 | 2112.0 | 2404.8 | Müdahalesiz politika |
| 4 | 2238.0 | 2404.8 | Müdahalesiz politika |
| 5 | 2364.0 | 2404.8 | Müdahalesiz politika |
| 6 | 2490.0 | 2404.8 | **Koşulsuz ikame** |
| 7 | 2616.0 | 2404.8 | **Koşulsuz ikame** |
| 8 | 2742.0 | 2404.8 | **Koşulsuz ikame** |
| 9 | 2868.0 | 2404.8 | **Koşulsuz ikame** |
| 10 | 2994.0 | 2404.8 | **Koşulsuz ikame** |

Müdahalesiz politikanın maliyeti **1734.0 + 126.0 × λ** doğrusuyla hesaplanır. Koşulsuz ikamenin maliyeti λ'dan bağımsızdır (**2404.8**). Bu politikada hiçbir firma karar adımı sonunda stoksuz kalmaz.
**Kesişim λ\* = 5.32. Tam sayılar için eşik λ ≥ 6.** Seçilen λ = 8 eşiğin üzerindedir.

Maliyetler eşitse son sütunda müdahalesiz politika gösterilir.
