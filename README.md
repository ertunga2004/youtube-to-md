# YouTube to Knowledge Markdown (`youtube-to-md`)

Bir veya daha fazla YouTube videosunu (veya playlist'i) zaman damgalı, görselleri ve kod bloklarını içeren UTF-8 Markdown bilgi notlarına (`.md`) dönüştüren hibrit CLI aracı.

## Özellikler

- **Katman 0 — Metadata, SponsorBlock & Playlist (`yt-dlp`):** Video başlığı, kanal, süre, YouTube bölümleri (`chapters`), playlist URL çözümleme (`--flat-playlist`, `--expand-playlist`, `--reverse-playlist`), `--skip-sponsors` ile SponsorBlock (`sponsor`/`selfpromo`/`interaction`) ayrıştırma, `--archive-file` ile artımlı devam etme ve parmak izi doğrulamalı yerel JSON önbelleği (`.yt2md_cache/`).
- **Katman 1 — Hibrit Transkripsiyon (`youtube-transcript-api` + `MarkItDown` + `faster-whisper`):**
  - Önce hızlı ve ücretsiz altyazı çekimi (`youtube-transcript-api`, ardından `markitdown[youtube-transcription]`).
  - Altyazı yoksa (veya `--transcript-backend whisper` seçilirse) `yt-dlp` ile sesi indirip yerel `faster-whisper` (veya `GEMINI_API_KEY` varsa Gemini Files API) ile tüm konuşmayı zaman damgalı metne dönüştürür; `--skip-sponsors` ile sponsor aralıklarındaki segmentler elenir.
- **Katman 2 — Paralel Multimodal Görsel & Kod Analizi (`OpenCode NVIDIA NIM` varsayılan + `google-genai` opsiyonel + `ffmpeg`):**
  - Varsayılan olarak yerel OpenCode CLI (`--llm-provider opencode`) üzerinden NVIDIA NIM (`nemotron-3.5-super-vl-120b-a12b` kare okuma + `nemotron-3-ultra-550b-a55b` tam zaman çizelgesi sentezi) kullanır; geçici HTTP 429/502/503/504 ve zaman aşımı hatalarında üstel geri çekilme (exponential backoff + jitter), paralel VLM batch (`--vlm-workers 3`) ve kısmi batch koruması uygular. `--llm-provider gemini` ile Gemini API, `--no-llm` / `--llm-provider none` ile deterministik yerel mod desteklenir.
  - `--extract-frames` (veya `--mode visual-code`) ile bölüm ofsetli (`+4s`, bölümlü videolarda otomatik `10..16` kare veya `--max-frames N`) `.png` karelerini paralel `ThreadPoolExecutor` (`--frame-workers 4`) ve disk önbelleğiyle `assets/<video_id>/` altına çıkarır, dHash algısal tekilleştirme (`--no-dedup-frames` ile kapatılabilir) uygular, konu içine tekil olarak gömer ve en alta katlanabilir tam zaman damgalı transkript (`--no-full-transcript` ile gizlenebilir) ekler.
- **Çapraz Sentez (`cross-video-synthesis.md`) & Kasa Önayarları:** Çoklu videolarda `--workers 2` ile eşzamanlı işleme, `10+` videoda önbellekli Map-Reduce sentezi; `--vault-preset bilig|obsidian` ve `--vault-index` (`bilig` önayarında `c:/bilig/knowledge/index.md` otomatik) ile kasa kavramlarıyla eşleşen `[[wikilink]]` bağlantıları ve atomik yazım uygular.

## Kurulum

```powershell
# Temel kurulum (altyazı + çevrimdışı testler)
pip install -e .

# Tüm özellikler (Gemini AI + yt-dlp + MarkItDown + faster-whisper)
pip install -e ".[all]"
```

> **Not:** Kare çıkarımı (`--extract-frames`) ve dHash tekilleştirme için sistemde `ffmpeg`, varsayılan multimodal analiz için yerel `opencode` CLI kurulu olmalıdır. Opsiyonel Gemini multimodal analiz (`--llm-provider gemini`) için `.env.example` dosyasını `.env` olarak kopyalayıp `GEMINI_API_KEY` değerini tanımlayın.

## Kullanım Örnekleri

```powershell
# Tek video bilgi notu (otomatik altyazı/ses + OpenCode NVIDIA NIM varsayılan analiz; --llm-provider gemini opsiyonel)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode knowledge

# Görsel, kod ve ekran görüntülerini (.png) çıkararak teknik not üretme (SponsorBlock atlama + paralel kare/VLM)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --extract-frames --skip-sponsors

# Hızlı soğuk multimodal profil (--fast: 6 kare + VLM modeliyle hızlı sentez)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --extract-frames --fast --skip-sponsors

# Paralellik, kare sınırı ve dHash tekilleştirme ayarlarıyla özelleştirilmiş koşu
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --max-frames 14 --frame-workers 4 --vlm-workers 3 --no-dedup-frames

# Gemini API ile analiz ve tam transkripti gizleme
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --llm-provider gemini --no-full-transcript

# Altyazısız videoda tüm metni sesten çıkarma (faster-whisper + dil tercihi)
yt2md "https://www.youtube.com/watch?v=VIDEO_ID" --transcript-backend whisper --whisper-model small --language tr

# Playlist veya &list= içeren URL'yi arşiv dosyasıyla artımlı/paralel işleme
yt2md "https://www.youtube.com/watch?v=VIDEO_ID&list=PL..." --expand-playlist --reverse-playlist --workers 2 --archive-file processed.txt --out-dir ./notes

# Bilig / Obsidian kasasına doğrudan aktarım (kavram indeksinden otomatik wikilink eşleme)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --vault-preset bilig --mode visual-code --extract-frames --skip-sponsors

# Çevrimdışı deterministik demo (fixture)
$env:PYTHONPATH="src"; py -3 -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo
```

## Testler

```powershell
$env:PYTHONPATH="src"; py -3 -m unittest discover -s tests -p "test_*.py" -v
```
