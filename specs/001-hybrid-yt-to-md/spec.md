# Feature Specification: Hibrit YouTube-to-Markdown Motoru (`001-hybrid-yt-to-md`)

**Status:** Implemented through Slice 4 (2026-12-08; offline-verified 21/21, live single-video E2E verified on OpenCode NVIDIA NIM)  
**Created:** 2026-12-05  
**Updated:** 2026-12-08

## 1. Problem Tanımı

Tek başına ham altyazı araçları (`markitdown`) altyazısız videolarda başarısız olmakta, ekrandaki slayt/kod/diyagram gibi görsel bilgileri kaçırmakta ve birden fazla videoyu tek bir tutarlı bilgi belgesinde sentezleyememektedir. `youtube-to-md`, deterministik altyazı/ses çıkarımı ile multimodal LLM ve ekran karesi analizini tek yerel CLI altında birleştirir.

## 2. Kullanıcı Senaryoları

### Senaryo 1: Tek Videodan Yapılandırılmış Bilgi Notu
- **Girdi:** Bir YouTube video URL'si ve çıktı modu (`knowledge`, `transcript`, `visual-code`).
- **Beklenen Sonuç:** Sistem video metadatası ile birlikte hibrit transkripti (`youtube-transcript-api` -> `MarkItDown` -> `faster-whisper`) ve varsayılan OpenCode NVIDIA NIM (`nemotron-3-nano-omni-30b-a3b-reasoning` kare okuma + `nemotron-3-ultra-550b-a55b` sentez, opsiyonel `--llm-provider gemini` veya `--no-llm`) analizini birleştirerek zaman damgalı, Türkçe/İngilizce başlıklı ve `<details>` tam transkriptli bir `.md` dosyası üretir.

### Senaryo 2: Altyazısız veya Görsel Ağırlıklı Video
- **Girdi:** Altyazısı kapalı bir yazılım dersi veya slayt/terminal sunumu URL'si (`--mode visual-code --extract-frames`).
- **Beklenen Sonuç:** Altyazı katmanları başarısız olduğunda sistem yerel `faster-whisper` (ve varsa Gemini Files API ses yedeği) üzerinden konuşmayı çözer; `ffmpeg` ile `+4s` bölüm ofsetli `.png` karelerini çıkarır, VLM ile okuyup konu içine gömer ve kod/Mermaid bloklarıyla Markdown'a aktarır.

### Senaryo 3: Çoklu Video / Playlist Sentezi
- **Girdi:** Birden fazla YouTube URL'si (`--url-file`) veya playlist URL'si (`--expand-playlist`, `--reverse-playlist`).
- **Beklenen Sonuç:** Sistem her video için ayrı not üretir ve `cross-video-synthesis.md` (kasa önayarında zaman damgalı dosya) içinde ortak temaları, zıt yaklaşımları ve tıklanabilir zaman damgalı kaynak bağlantılarını sentezler (`10+` videoda Map-Reduce).

## 3. Fonksiyonel Gereksinimler

- **FR-01:** CLI (`yt2md`) üzerinden tek URL, 11 karakterlik video ID, çoklu URL dosyası (`--url-file`) ve playlist URL'si (`--expand-playlist`, `--reverse-playlist`) kabul edilmelidir.
- **FR-02:** Her video için önce yerel önbellek (`.yt2md_cache/<video_id>/`, `--cache-dir` ile değiştirilebilir) kontrol edilmeli, aynı video tekrar çekilmemelidir (`--no-cache` hariç).
- **FR-03:** Çıktı Markdown dosyaları standart YAML frontmatter (`title`, `url`, `video_id`, `channel`, `duration`, `mode`, `transcript_status`, `source_kind`, varsa `llm_model`, `generated_at`) ve `--vault-preset bilig|obsidian` ile ek kasa alanları/etiketleri içermelidir.
- **FR-04:** `--dry-run` bayrağı ile indirme veya LLM çağrısı yapmadan girdi doğrulaması ve playlist çözümü raporlanabilmelidir.
- **FR-05:** Tüm zaman damgaları tıklanabilir YouTube deep-link formatında üretilmelidir (örn. `[12:34](https://www.youtube.com/watch?v=ID&t=754s)`).
- **FR-06:** Görsel kareler `assets/<video_id>/` altında `.png` olarak saklanmalı, analizde inline gömülenler alt galeride yinelenmemeli ve çıktı dosyaları atomik olarak yazılmalıdır.

## 4. Başarı Kriterleri

- [x] Altyazılı teknik bir videonun `visual-code` + `--extract-frames` modunda OpenCode NVIDIA NIM ile tek komutla eksiksiz `.md` + `.png` çıktısına dönüşmesi (canlı doğrulandı: `FLSmKg4qhlA`, `i4B--5r-K-4`).
- [x] Altyazısız videoda otomatik olarak `faster-whisper` ses transkripsiyonuna düşülmesi (canlı doğrulandı: `jNQXAC9IVRw`).
- [x] Çoklu videoda `cross-video-synthesis.md` çapraz sentezinin her ortak başlıkta kaynak zaman damgası vermesi (canlı 2-video + 21 çevrimdışı test doğrulandı).
- [ ] Canlı playlist (`--expand-playlist`) ve 10+ video Map-Reduce uçtan uca koşusunun doğrulanması.
