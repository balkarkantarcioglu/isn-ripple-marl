# İç içe geçmiş tedarik ağlarında dalgalanma etkisine karşı iş birliği

Bu depoda, Balkar Kantarcıoğlu'nun Yıldız Teknik Üniversitesi'nde Prof. Dr. Bora Çekyay danışmanlığında hazırladığı yüksek lisans tezinin kodu ve deney sonuçları bulunmaktadır. Tezin başlığı *İç İçe Geçmiş Tedarik Ağlarında Dalgalanma Etkisine Karşı İş Birliği: Çok Ajanlı Pekiştirmeli Öğrenme ile Dağıtık Karar Verme*'dir.

Tezde, aynı tedarikçiden malzeme alan üç firmanın bir kesinti sırasında nasıl iş birliği yapabileceği incelenmiştir. Firmalar adına karar veren ajanlar iş birliğini pekiştirmeli öğrenmeyle, yani simülasyonda deneyerek öğrenmiştir. Öğrenilen politikalar önceden belirlenmiş kurallarla, dinamik programlamayla ve matematiksel optimizasyonla karşılaştırılmıştır. Üç firmalı ağ, Ivanov'un (2026) çalışmasındaki modelden alınmıştır.

Modelin kuralları ve maliyet hesabı [docs/MODEL.md](docs/MODEL.md) dosyasında anlatılmaktadır. Senaryolar ve deneylerin nasıl çalıştırılacağı ise [docs/DENEYLER.md](docs/DENEYLER.md) dosyasındadır.

## Kurulum

Kod Windows, macOS ve Linux'ta çalışacak biçimde yazılmıştır. Önce [Git](https://git-scm.com/downloads) ile [uv](https://docs.astral.sh/uv/getting-started/installation/) kurulmalıdır. Bilgisayarda uygun bir Python sürümü (3.10, 3.11 ya da 3.12) yoksa onu da uv indirir.

Windows'ta ikisi de PowerShell'den kurulabilir. Kurulum bitince yeni bir PowerShell penceresi açılmalıdır.

```powershell
winget install --id=Git.Git -e
winget install --id=astral-sh.uv -e
```

Mac'te [Homebrew](https://brew.sh/) kullanılabilir. Buradaki `cbc`, kesin çözümlerden birini hesaplayan çözücüdür ve yalnızca Apple işlemcili Mac'lerde ayrıca kurulur. Öteki bilgisayarlarda bir sonraki adımda kendiliğinden gelir.

```bash
brew install git uv cbc
```

Bundan sonraki komutlar bütün işletim sistemlerinde aynıdır. Kütüphaneler, `uv.lock` dosyasında yazılı sürümleriyle kurulur.

```
git clone https://github.com/balkarkantarcioglu/isn-ripple-marl.git
cd isn-ripple-marl
uv sync --extra rl --extra analysis --extra dev
```

## Çalıştırma

Başlangıç için en kısa yol, referans modeli çalıştırmaktır.

```bash
uv run python experiments/run_replication.py
```

Kesinti olmadığında 114 sipariş zamanında karşılanır. Kesinti olduğunda firmalar birbirine destek vermezse bu sayı 78'e iner. Destek hemen başlayabiliyorsa sayı yeniden 114'e çıkar, ancak 28 gün sonra başlayabiliyorsa 105'te kalır.

Kurulumun doğru yapılıp yapılmadığı testlerle denetlenebilir. Testlerde hesaplanan değerler, tezin kayıtlı değerleriyle karşılaştırılır.

```bash
uv run pytest
```

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/isn_ripple/` | Simülasyon, kurallar, kesin çözümler ve ajanların eğitildiği ortamlar |
| `experiments/` | Deney programları |
| `scripts/` | Deney ayarlarını oluşturan ve sonuçları özetleyen programlar |
| `configs/` | Modelin ve deneylerin ayarları |
| `data/` | Deney sonuçları |
| `tests/` | Testler |
| `docs/` | Modelin ve deneylerin anlatımı |

Eğitilmiş modeller ve günlük kayıtlar çok yer kapladığı için depoya eklenmemiştir, istek üzerine paylaşılmaktadır.

## Atıf ve lisans

Kod [MIT lisansıyla](LICENSE) paylaşılmaktadır. Kodu ya da sonuçları kullanan çalışmalarda teze atıf verilmesi rica olunur.

> Kantarcıoğlu, B. (2026). *İç İçe Geçmiş Tedarik Ağlarında Dalgalanma Etkisine Karşı İş Birliği: Çok Ajanlı Pekiştirmeli Öğrenme ile Dağıtık Karar Verme* [Yüksek lisans tezi]. Yıldız Teknik Üniversitesi.

Üç firmalı ağın alındığı çalışmanın künyesi aşağıdadır.

> Ivanov, D. (2026). Collaborative emergency adaptation for ripple effect mitigation in intertwined supply networks. *Annals of Operations Research*, *359*(2), 1727-1743. https://doi.org/10.1007/s10479-023-05408-0

Kod yazılırken Claude Code (Anthropic) aracından yararlanılmıştır. Bu araç, tezin yapay zeka kullanım beyanında Claude (Anthropic) adıyla geçmektedir.
