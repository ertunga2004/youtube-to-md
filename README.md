# YouTube to Knowledge Markdown (`youtube-to-md`)

Bir veya daha fazla YouTube videosunu (veya playlist'i) zaman damgalı, görselleri ve kod bloklarını içeren UTF-8 Markdown bilgi notlarına (`.md`) dönüştüren hibrit CLI aracı.

## Özellikler

- **Katman 0 — Metadata & Playlist (`yt-dlp`):** Video başlığı, kanal, süre, YouTube bölümleri (`chapters`) ve playlist URL çözümleme (`--flat-playlist`). Yerel JSON önbelleği (`.yt2md_cache/`).
- **Katman 1 — Hibrit Transkripsiyon (`youtube-transcript-api` + `MarkItDown` + `faster-whisper`):**
  - Önce hızlı ve ücretsiz altyazı çekimi (`youtube-transcript-api`, ardından `markitdown[youtube-transcription]`).
  - Altyazı yoksa (veya `--transcript-backend whisper` seçilirse) `yt-dlp` ile sesi indirip yerel `faster-whisper` (veya `GEMINI_API_KEY` varsa Gemini Files API) ile tüm konuşmayı zaman damgalı metne dönüştürür.
- **Katman 2 — Multimodal Görsel & Kod Analizi (`google-genai` + `ffmpeg`):**
  - Gemini Interactions API (`gemini-4-hydrogen` / `gemini-4-neon`) ile transkripte dayalı (grounded) bilgi notları, ekrandaki kod blokları, slayt özetleri ve Mermaid diyagramları üretir.
  - `--extract-frames` (veya `--mode visual-code`) ile önemli anların `.png` karelerini `assets/<video_id>/` altına çıkarıp Markdown'a gömer.
- **Çapraz Sentez (`cross-video-synthesis.md`):** Çoklu videolarda ortak temaları, farklı yaklaşımları ve zaman damgalı kaynak bağlantılarını tek raporda birleştirir.

## Kurulum

```powershell
# Temel kurulum (altyazı + çevrimdışı testler)
pip install -e .

# Tüm özellikler (Gemini AI + yt-dlp + MarkItDown + faster-whisper)
pip install -e ".[all]"
```

> **Not:** Kare çıkarımı (`--extract-frames`) için sistemde `ffmpeg` kurulu olmalıdır. Gemini multimodal analiz için `.env.example` dosyasını `.env` olarak kopyalayıp `GEMINI_API_KEY` değerini tanımlayın.

## Kullanım Örnekleri

```powershell
# Tek video bilgi notu (otomatik altyazı/ses + varsa Gemini analiz)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode knowledge

# Görsel, kod ve ekran görüntülerini (.png) dahil ederek teknik not çıkarma
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --extract-frames

# Altyazısız videoda tüm metni sesten çıkarma (faster-whisper)
yt2md "https://www.youtube.com/watch?v=VIDEO_ID" --transcript-backend whisper --whisper-model small

# Playlist veya çoklu URL dosyası
yt2md "https://www.youtube.com/playlist?list=PL..." --out-dir ./notes

# Bilig / Obsidian kasasına doğrudan aktarım (Inbox)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --vault-preset bilig --mode visual-code --extract-frames

# Çevrimdışı deterministik demo (fixture)
$env:PYTHONPATH="src"; py -3 -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo
```

## Testler

```powershell
$env:PYTHONPATH="src"; py -3 -m unittest discover -s tests -p "test_*.py" -v
```
