# Model

Bu dosyada simülasyonun kuralları özetlenmekte ve bu kuralların kodun neresinde olduğu gösterilmektedir. Kuralların gerekçesi tezin 3. bölümünde anlatılmıştır.

## Ağ

Ağda ortak bir tedarikçi ve üç firma vardır. Tedarikçi üç firmaya da aynı malzemeyi göndermekte, her firma bu malzemeyle kendi müşterisi için üretim yapmaktadır. Bir birim malzemeden bir birim ürün çıkar. Malzeme ile ürün ayrı stoklarda tutulur ve 120 günlük simülasyonun başında her firmada ikisinden de 4 birim bulunur.

Müşteriler 3 günde bir sipariş verir. Ürün müşteriye 4 günde ulaşır, siparişin zamanında karşılanmış sayılması için bu sürenin 5 günü aşmaması gerekir. Siparişin tamamını karşılayamayan firma o siparişi kaybeder. Firma, eldeki ve yoldaki malzemesinin toplamı 2 birime ya da altına indiğinde bu toplamı yeniden 4 birime çıkaracak kadar malzeme sipariş eder. Bu malzeme tedarikçiden 2 günde gelir.

Tedarikçi 58. günde durur ve 118. günde yeniden başlar. Firmalar aradaki 60 günü ellerindeki stokla ve birbirlerinden aldıkları destekle geçirir.

## İş birliği

Firmalar birbirine iki yoldan destek olabilir. Birincisi paylaşımdır. Stoku olan firma, ortak malzemesinin 2 birimi aşan kısmını komşusuna gönderir. İkincisi ikamedir. Komşu firma bu kez ortak malzemenin yerine kullanılabilecek başka bir malzeme üretir. İki yolda da malzeme, istendikten 4 gün sonra gelir.

İkame, ortak malzemeden ayrı bir stokta tutulur ve başka bir firmaya verilemez. Bu nedenle üretimde önce ikame harcanır, böylece paylaşılabilen malzeme elde kalır.

Öğrenen ajanlar bu yollardan yalnızca ikameyi kullanmaktadır. Ajan her gün ya bekler ya da ikame ister.

## Maliyet

Politikalar, ağın toplam maliyetiyle karşılaştırılmaktadır. Bu maliyette stokta bekleyen her birim için günde 1, kaybedilen her sipariş için 5, ikame olarak üretilen her birim için 1,2 birim hesaplanır. Ürünü de malzemesi de kalmayan bir firma için ayrıca her gün 8 birimlik bir ceza eklenir. Tezde bu ceza yaşayabilirlik cezası adıyla, katsayısı da λ ile anılmaktadır.

Kısmi karşılama senaryosunda firma, siparişin elindeki ürünle karşılayabildiği kısmını gönderir. Bu senaryoda kayıp satış cezası sipariş başına değil, eksik kalan birim başına hesaplanır.

## Ayarlar

Modelin temel değerleri `configs/baseline_daily.yaml` dosyasındadır. Referans çalışmanın sonuçları ise `configs/baseline.yaml` ile yeniden elde edilir. Bazı kuralların kodda birden çok seçeneği vardır ve hangisinin kullanılacağı deney tanımındaki `config_overrides` bölümünde yazılıdır. Tezin deneylerinde aşağıdaki seçenekler kullanılmıştır.

| Seçenek | Değer | Anlamı |
|---|---|---|
| `uretim.p_yenileme` | `hedefe_tamamla` | Ürün stoku, malzeme yettiği ölçüde 4 birime tamamlanır |
| `uretim.dogrudan_uretim` | `her_zaman` | Ürün yetmediğinde malzeme, kesinti dışında da o gün ürüne dönüştürülür |
| `envanter.kayip_tedarik` | `dusulur` | Kesintide kaybolan tedarik siparişi stok pozisyonundan düşülür |
| `envanter.toparlanma_kontrolu` | `true` | Tedarikçi yeniden başlayınca her firma stok pozisyonunu denetler |
| `envanter.ikame_stogu` | `ayri` | İkame, ortak malzemeden ayrı bir stokta tutulur |
| `disrupsiyon.pencere_baslangici` | `gercek` | İş birliği, kesintinin gerçekten başladığı günden itibaren yapılabilir |
| `karar.b1_zaman` | `gun_basi` | Paylaşım öncelikli kural da ajanlar gibi gün başında karar verir |
| `karar.eylem_kumesi` | `bekle_ikame` | Ajanın seçenekleri beklemek ve ikame istemektir |
| `karar.merkezi_eylem` | `firma_basina` | Merkezi ajan her firma için ayrı karar verir |
| `karar.uyum_herkese` | `true` | Uyum süresi bütün politikalar için geçerlidir |
| `gozlem.yoldaki` | `true` | Ajan, yoldaki malzemenin varış günlerini görür |
| `gozlem.butce_varis` | `true` | Ajan, yeni isteğin varacağı dönemde kalan ikame kapasitesini ve varış gününün dönemdeki sırasını da görür (yalnız `g11b` ve `g11bt`) |
| `stokastisite.ilk_bolum` | `akistan` | Eğitimin ilk bölümünün tohumu da öteki bölümlerinki gibi tohum akışından alınır |
| `stokastisite.rng_akislari` | `ayri` | Talep, kesinti ve teslim süresi ayrı rassal sayı akışlarından üretilir |

## Koddaki yerler

| Konu | Dosya |
|---|---|
| Tedarikçi, firma ve müşteri | `src/isn_ripple/topology/nodes.py` |
| Ağın kurulması | `src/isn_ripple/topology/network.py` |
| Paylaşım ve ikame | `src/isn_ripple/simulation/collaboration.py` |
| Talep, kesinti ve teslim süresi dağılımları | `src/isn_ripple/simulation/stochasticity.py` |
| Sipariş ve stok ölçümleri | `src/isn_ripple/simulation/metrics.py` |
| Merkezi ajanın ortamı | `src/isn_ripple/rl/gym_env.py` |
| Dağıtık ajanların ortamı | `src/isn_ripple/rl/pettingzoo_env.py` |
| Kısıtlı DP | `src/isn_ripple/baselines/dp_rl_space.py` |
| Ortak kısıtlı DP | `src/isn_ripple/baselines/dp_joint.py` |
| Serbest DP | `src/isn_ripple/baselines/dp_central.py` |
| Geleceği bilen planlayıcı | `src/isn_ripple/baselines/b3_oracle_env.py` |
