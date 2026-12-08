# YouTube to Knowledge Markdown (`youtube-to-md`)

Bir veya daha fazla YouTube videosunu (veya playlist'i) zaman damgalı, görselleri ve kod bloklarını içeren UTF-8 Markdown bilgi notlarına (`.md`) dönüştüren hibrit CLI aracı.

## Özellikler

- **Katman 0 — Metadata & Playlist (`yt-dlp`):** Video başlığı, kanal, süre, YouTube bölümleri (`chapters`), playlist URL çözümleme (`--flat-playlist`, `--expand-playlist`, `--reverse-playlist`) ve yerel JSON önbelleği (`.yt2md_cache/`).
- **Katman 1 — Hibrit Transkripsiyon (`youtube-transcript-api` + `MarkItDown` + `faster-whisper`):**
  - Önce hızlı ve ücretsiz altyazı çekimi (`youtube-transcript-api`, ardından `markitdown[youtube-transcription]`).
  - Altyazı yoksa (veya `--transcript-backend whisper` seçilirse) `yt-dlp` ile sesi indirip yerel `faster-whisper` (veya `GEMINI_API_KEY` varsa Gemini Files API) ile tüm konuşmayı zaman damgalı metne dönüştürür.
- **Katman 2 — Multimodal Görsel & Kod Analizi (`OpenCode NVIDIA NIM` varsayılan + `google-genai` opsiyonel + `ffmpeg`):**
  - Varsayılan olarak yerel OpenCode CLI (`--llm-provider opencode`) üzerinden NVIDIA NIM (`nemotron-3.5-super-vl-120b-a12b` kare okuma + `nemotron-3-ultra-550b-a55b` tam zaman çizelgesi sentezi) kullanır; `--llm-provider gemini` ile Gemini API seçeneği, `--no-llm` / `--llm-provider none` ile deterministik yerel mod desteklenir.
  - `--extract-frames` (veya `--mode visual-code`) ile bölüm ofsetli (`+4s`, varsayılan `--max-frames 10`) `.png` karelerini `assets/<video_id>/` altına çıkarır, konu içine gömer ve en alta katlanabilir tam zaman damgalı transkript (`--no-full-transcript` ile gizlenebilir) ekler.
- **Çapraz Sentez (`cross-video-synthesis.md`) & Kasa Önayarları:** Çoklu videolarda ortak temaları, farklı yaklaşımları ve zaman damgalı kaynak bağlantılarını birleştirir (`10+` videoda Map-Reduce); `--vault-preset bilig|obsidian` ile YAML etiketleri, wikilink'ler ve atomik yazım uygular.

## Kurulum

```powershell
# Temel kurulum (altyazı + çevrimdışı testler)
pip install -e .

# Tüm özellikler (Gemini AI + yt-dlp + MarkItDown + faster-whisper)
pip install -e ".[all]"
```

> **Not:** Kare çıkarımı (`--extract-frames`) için sistemde `ffmpeg`, varsayılan multimodal analiz için yerel `opencode` CLI kurulu olmalıdır. Opsiyonel Gemini multimodal analiz (`--llm-provider gemini`) için `.env.example` dosyasını `.env` olarak kopyalayıp `GEMINI_API_KEY` değerini tanımlayın.

## Kullanım Örnekleri

```powershell
# Tek video bilgi notu (otomatik altyazı/ses + OpenCode NVIDIA NIM varsayılan analiz; --llm-provider gemini opsiyonel)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode knowledge

# Görsel, kod ve ekran görüntülerini (.png) dahil ederek teknik not çıkarma (varsayılan OpenCode NVIDIA NIM)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --extract-frames --max-frames 10

# Gemini API ile analiz ve tam transkripti gizleme
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --llm-provider gemini --no-full-transcript

# Altyazısız videoda tüm metni sesten çıkarma (faster-whisper + dil tercihi)
yt2md "https://www.youtube.com/watch?v=VIDEO_ID" --transcript-backend whisper --whisper-model small --language tr

# Playlist veya &list= içeren URL'yi ters sırada (en yeni -> en eski) genişletme
yt2md "https://www.youtube.com/watch?v=VIDEO_ID&list=PL..." --expand-playlist --reverse-playlist --out-dir ./notes

# Bilig / Obsidian kasasına doğrudan aktarım (Inbox)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --vault-preset bilig --mode visual-code --extract-frames

# Çevrimdışı deterministik demo (fixture)
$env:PYTHONPATH="src"; py -3 -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo
```

## Testler

```powershell
$env:PYTHONPATH="src"; py -3 -m unittest discover -s tests -p "test_*.py" -v
```
