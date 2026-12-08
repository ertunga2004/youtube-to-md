# Sistem Mimarisi (`youtube-to-md`)

## 1. Genel Bakış

Sistem, deterministik veri çekimi (`yt-dlp`, `youtube-transcript-api`, `MarkItDown`, yerel `faster-whisper`) ile çok katmanlı multimodal görsel/kod analizini (**varsayılan OpenCode CLI üzerinden NVIDIA NIM** ve opsiyonel **Gemini Interactions API**) birleştiren **4 katmanlı** bir pipeline olarak tasarlanmıştır.

```mermaid
flowchart TD
    IN["Girdi: 1..N YouTube URL, --url-file veya Playlist"] --> L0["Katman 0: URL, Metadata & Playlist Çözümleyici (urls.py, metadata.py, cache.py)"]
    L0 --> L1["Katman 1: Hibrit Transkripsiyon (youtube-transcript-api -> MarkItDown -> faster-whisper / Gemini Audio)"]
    L1 --> CACHE["Yerel JSON Önbellek (.yt2md_cache/{video_id}/)"]
    L0 --> FRAMES["Kare Çıkarımı (frames.py: yt-dlp -g akış arama + ffmpeg -ss, +4s bölüm ofseti)"]
    CACHE --> L2["Katman 2: Multimodal Analiz (opencode_runner.py + analyzer.py)"]
    FRAMES --> L2
    L2 -->|"Varsayılan: OpenCode NVIDIA NIM"| NIM["VLM (nemotron-3.5-super-vl-120b-a12b, 4'lü kare) -> Sentez (nemotron-3-ultra-550b-a55b)"]
    L2 -->|"Opsiyonel: --llm-provider gemini"| GEM["Gemini Interactions API (gemini-4-hydrogen / gemini-4-neon, 503 & --download-fallback)"]
    L2 -->|"--no-llm / --mode transcript"| DET["Deterministik Yerel Bölümleme"]
    NIM --> L3["Katman 3: Markdown Şablon & Sentez Motoru (formatter.py)"]
    GEM --> L3
    DET --> L3
    L3 -->|"2–10 video: Doğrudan | 10+ video: Map-Reduce (8'li batch)"| OUT["Çıktı: UTF-8 .md + assets/{video_id}/*.png + cross-video-synthesis.md"]
```

## 2. Katman Sorumlulukları

### Katman 0: URL, Metadata, Playlist & Önbellek (`urls.py`, `metadata.py`, `cache.py`)
- Tek video URL (`watch?v=`, `youtu.be/`, `shorts/`, `embed/`, `live/`), 11 karakterlik ham video ID, `--url-file` ve Playlist URL'lerini normalize eder.
- `--expand-playlist` ile `watch?v=...&list=...` bağlantılarını tam playlist'e açar; `--reverse-playlist` ile sırayı tersine çevirir (`yt-dlp --flat-playlist --dump-single-json`).
- `yt-dlp --dump-json --skip-download` ile başlık, kanal, süre, yayın tarihi ve YouTube bölüm (`chapters`) işaretçilerini alır; `.yt2md_cache/<video_id>/` altında önbellekler (`--no-cache` ile kapatılabilir).

### Katman 1: Hibrit Transkripsiyon (`transcript.py`, `audio_transcribe.py`)
- Varsayılan `auto` zinciri sırasıyla şunları dener ve sonucu `.yt2md_cache/<video_id>/transcript.json` içine kaydeder:
  1. `youtube-transcript-api` (`--language` tercihine göre, yoksa mevcut ilk altyazı dili).
  2. `markitdown[youtube-transcription]` (`MarkItDown().convert`).
  3. `faster-whisper` (`yt-dlp` ile ses indirme + `ffmpeg` PCM çözümleme + yerel `WhisperModel`, CUDA hatasında otomatik CPU geçişi; başarısız olursa ve `GEMINI_API_KEY` tanımlıysa Gemini Files API ses transkripsiyonu).
- `--transcript-backend {auto,yt-api,markitdown,whisper}` ile doğrudan belirli katman seçilebilir.

### Katman 2: Multimodal Analiz & Kare Çıkarımı (`opencode_runner.py`, `analyzer.py`, `frames.py`)
- **Varsayılan Sağlayıcı (`--llm-provider opencode`):**
  - `opencode_runner.py` yerel `opencode.exe` ikilisini `OPENCODE_PURE=1`, `stdin=subprocess.DEVNULL`, `permissions/policies=deny`, proje dışı config kapalı ve `https://integrate.api.nvidia.com/v1` sabitlenmiş izole ortamda çalıştırır; yalnızca `nvidia/*` modellerine izin verir.
  - İki aşamalı analiz (`analyze_video_with_opencode`):
    1. **Kare Okuma (`--vlm-model`, varsayılan `nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b`):** Çıkarılan `.png` karelerini 4'lü gruplar halinde okuyup `INFORMATIVE` / `SKIP` ve ekran içi kod/diyagram/UI notları çıkarır (batch bazlı önbelleklenir).
    2. **Tam Zaman Çizelgesi Sentezi (`--synth-model`, varsayılan `nvidia/nvidia/nemotron-3-ultra-550b-a55b`):** Transkript + bölümler + VLM görsel notlarını birleştirip tüm videoyu kapsayan Markdown gövdesi ve sonda `{"tags": [...]}` JSON bloğu üretir (hata durumunda `vlm_model`'e düşer).
- **Opsiyonel Sağlayıcı (`--llm-provider gemini`):**
  - `google-genai` Interactions API (`gemini-4-hydrogen`, 503 hatasında backoff + `gemini-4-neon` geçişi).
  - `--download-fallback`: Public YouTube URI reddedilirse `yt-dlp` ile 720p MP4 indirip Gemini Files API (`client.files.upload`) üzerinden analiz eder.
- **Kare Çıkarımı (`frames.py`):**
  - `--mode visual-code` veya `--extract-frames` aktifse `--max-frames` (varsayılan `10`) kadar `.png` kareyi `assets/<video_id>/` klasörüne çıkarır.
  - Önce `yt-dlp -g` ile akış URL'si çözülüp `ffmpeg -ss` ile doğrudan uzak aralık okuma (fast stream-seek) denenir; başarısız olursa geçici tam video indirme yedeğine geçilir.
  - Bölüm varsa başlangıç geçiş ekranını atlamak için akıllı **`+4s` yerleşim ofseti** ve bölüm sayısı `--max-frames` değerini aşarsa zaman çizelgesine eşit aralıklı örnekleme uygulanır.

### Katman 3: Markdown Şablon, Sentez & Kasa Motoru (`formatter.py`, `cli.py`)
- **Dil & Dosya Adlandırma:** `detect_primary_language()` video başlığı ve ilk segmentlerden `tr`/`en` dilini algılar (`--language` ile zorlanabilir). `slugify_ascii()` Türkçe karakterleri ASCII'ye çevirir (`<video_id>-<ascii-slug>.md`).
- **Zengin Markdown Çıktısı:**
  - YAML Frontmatter (`title`, `url`, `video_id`, `channel`, `duration`, `mode`, `transcript_status`, `source_kind`, `llm_model`, `generated_at`).
  - `--vault-preset bilig|obsidian` ile YAML `tags`, `[[wikilink]]` ana temalar; `bilig` önayarında ek olarak `kind: "source"`, `source_type: "youtube"`, `visibility: "internal"` ve varsayılan hedef `c:/bilig/📥 000-Inbox/YouTube`.
  - Analiz metninde konu içine gömülen kareler alt kısımdaki `## Önemli Görsel Kareler` galerisinde tekrarlanmaz (tekilleştirme).
  - `--no-full-transcript` verilmedikçe `knowledge` ve `visual-code` notlarının en altına `<details>` içinde katlanabilir tam zaman damgalı transkript eklenir.
  - Tüm dosya yazımları `write_note_atomic()` ile geçici kardeş dosya üzerinden atomik yapılır.
- **Çoklu Video & Map-Reduce:** 2–10 videoda doğrudan grup sentezi (`synthesize_videos_with_opencode` / `synthesize_videos_with_gemini`), 10+ videoda 8'li batch map + final reduce ile `cross-video-synthesis.md` (vault preset aktifken `cross-video-synthesis-YYYYMMDD-HHMMSS.md`) üretilir.

## 3. Bilinen Sınırlar ve Açık Riskler

| Sınır / Risk | Teknik Neden | Mevcut Durum / Planlanan Çözüm |
| :--- | :--- | :--- |
| **NVIDIA NIM Rate-Limit (429)** | `opencode_runner.py` içinde HTTP 429 / ağ zaman aşımı için exponential backoff + jitter bulunmuyor. | Yalnızca `synth_model` hatasında `vlm_model` yedeği var; Faz 3'te retry/backoff eklenecek. |
| **Kare Sayısı vs Bölüm Sayısı** | Varsayılan `--max-frames 10` değeri 10+ bölümlü videolarda bazı bölümleri atlar; LLM aynı kareyi komşu bölümlere gömebilir. | `--max-frames` CLI üzerinden artırılabilir; gelecekte sahne değişim algılama ve algısal tekilleştirme planlı. |
| **Sıralı Alt Süreç Maliyeti** | `ffmpeg` kare çıkarımı ve VLM 4'lü batch çağrıları sıralı çalışır (ör. 10 dk videoda ~316s toplam süre). | Faz 3'te `ThreadPoolExecutor` paralelliği, kare önbelleği ve VLM öncesi çözünürlük optimizasyonu planlı. |
| **Playlist & Map-Reduce Canlı E2E** | `expand_playlist_urls` ve 10+ video Map-Reduce yalnızca çevrimdışı birim testlerle doğrulandı. | Canlı playlist kabul testi henüz yapılmadı. |
| **Private / Unlisted (`--download-fallback`)** | `yt-dlp` + Gemini Files API akışı yalnızca birim testte mock'landı. | Canlı unlisted video testi bekleniyor. |
