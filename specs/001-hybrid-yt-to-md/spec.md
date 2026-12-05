# Feature Specification: Hibrit YouTube-to-Markdown Motoru (`001-hybrid-yt-to-md`)

**Status:** Draft  
**Created:** 2026-12-05  

## 1. Problem Tanımı

Mevcut `markitdown` aracı YouTube URL'lerinden yalnızca ham altyazı metnini çekmektedir. Altyazısı olmayan videolarda çalışmamakta, ekrandaki slayt/kod/diyagram gibi görsel bilgileri kaçırmakta ve birden fazla videoyu tek bir tutarlı bilgi belgesinde sentezleyememektedir.

## 2. Kullanıcı Senaryoları

### Senaryo 1: Tek Videodan Yapılandırılmış Bilgi Notu
- **Girdi:** Bir YouTube video URL'si ve çıktı modu (`transcript`, `knowledge`, `visual-code`).
- **Beklenen Sonuç:** Sistem video metadatası ile birlikte (varsa) MarkItDown transkriptini ve Gemini multimodal analizini birleştirerek zaman damgalı, başlıklandırılmış bir `.md` dosyası üretir.

### Senaryo 2: Altyazısız veya Görsel Ağırlıklı Video
- **Girdi:** Altyazısı kapalı bir yazılım dersi veya slayt sunumu URL'si.
- **Beklenen Sonuç:** Katman 1 başarısız olduğunda sistem hata verip durmaz; Katman 2 (Gemini) üzerinden videoyu doğrudan ses+görüntü olarak analiz eder, ekrandaki kodları ve slaytları Markdown'a aktarır.

### Senaryo 3: Çoklu Video / Playlist Sentezi
- **Girdi:** 2 ile 10 arası YouTube URL'si veya bir playlist linki.
- **Beklenen Sonuç:** Sistem videolar arası ortak kavramları, farklı görüşleri/yaklaşımları ve birleşik aksiyon/öğrenme özetini tek bir sentez `.md` dosyasında (ve istenirse her video için ayrı alt notlarla) üretir.

## 3. Fonksiyonel Gereksinimler

- **FR-01:** CLI üzerinden tek URL, çoklu URL dosyası (`urls.txt`) veya playlist URL'si kabul edilmelidir.
- **FR-02:** Her video için önce yerel önbellek (`.cache/<video_id>/`) kontrol edilmeli, aynı video tekrar analiz edilmemelidir (`--force` hariç).
- **FR-03:** Çıktı Markdown dosyaları mutlaka standart YAML frontmatter (`title`, `url`, `channel`, `duration`, `mode`, `generated_at`) içermelidir.
- **FR-04:** `--dry-run` bayrağı ile API çağrısı yapmadan kaç video işleneceği, toplam süre, altyazı durumu ve kullanılacak strateji (Direct vs Map-Reduce) raporlanabilmelidir.
- **FR-05:** Tüm zaman damgaları tıklanabilir YouTube deep-link formatında üretilebilmelidir (örn. `[12:34](https://www.youtube.com/watch?v=ID&t=754s)`).

## 4. Başarı Kriterleri

- Altyazılı bir 20 dakikalık teknik videonun `knowledge` + `visual-code` modunda tek komutla eksiksiz `.md` çıktısına dönüşmesi.
- Altyazısız bir videoda MarkItDown hatasına rağmen pipeline'ın kesintisiz Gemini analizine düşmesi.
- 3 farklı videodan oluşan bir setin tek bir karşılaştırmalı sentez `.md` dosyasına dönüştürülmesi.
