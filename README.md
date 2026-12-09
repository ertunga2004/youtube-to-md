# YouTube & Local Media to Knowledge Markdown (`youtube-to-md`)

Bir veya daha fazla YouTube videosunu, playlist'i ya da yerel video/ses dosyasını (`.mp4`, `.mkv`, `.webm`, `.mov`, `.mp3`, `.wav`, `.m4a`) zaman damgalı, görselleri ve kod bloklarını içeren UTF-8 Markdown bilgi notlarına (`.md`) dönüştüren hibrit CLI aracı.

## Özellikler

- **Katman 0 — Metadata, SponsorBlock, Yerel Medya & Playlist (`yt-dlp` / `ffprobe`):** Video başlığı, kanal, süre, YouTube bölümleri (`chapters`), playlist URL çözümleme (`--flat-playlist`, `--expand-playlist`, `--reverse-playlist`), `--skip-sponsors` ile SponsorBlock (`sponsor`/`selfpromo`/`interaction`) ayrıştırma, `--archive-file` ile artımlı devam etme, yerel medya dosyaları için `ffprobe` metadata okuma ve parmak izi doğrulamalı yerel JSON önbelleği (`.yt2md_cache/`).
- **Katman 1 — Hibrit Transkripsiyon & Zaman Penceresi (`youtube-transcript-api` + `MarkItDown` + `faster-whisper`):**
  - Önce hızlı ve ücretsiz altyazı çekimi (`youtube-transcript-api`, ardından `markitdown[youtube-transcription]`); yerel dosyalarda önce yan altyazı (`.srt`/`.vtt`), yoksa `faster-whisper` (`av<19` uyumlu) çalıştırılır.
  - Altyazı yoksa (veya `--transcript-backend whisper` seçilirse) `yt-dlp` ile sesi indirip yerel `faster-whisper` (veya `GEMINI_API_KEY` varsa Gemini Files API) ile tüm konuşmayı zaman damgalı metne dönüştürür; `--skip-sponsors` ile sponsor aralıklarındaki segmentler elenir ve `--from` / `--to` ile orijinal zaman damgaları korunarak belirli bir zaman aralığına odaklanılır.
- **Katman 2 — Paralel Multimodal Görsel & Kod Analizi (`OpenCode NVIDIA NIM` varsayılan + `google-genai` opsiyonel + `ffmpeg`):**
  - Varsayılan olarak yerel OpenCode CLI (`--llm-provider opencode`) üzerinden NVIDIA NIM (`nemotron-3-nano-omni-30b-a3b-reasoning` kare okuma + `nemotron-3-ultra-550b-a55b` tam zaman çizelgesi sentezi) kullanır; `--why` ile odak sorusu/hedefi (`why_fp` önbellek ayrımıyla), uzun videolarda `15s` örtüşmeli (overlap) kronolojik parça sentezi, `--grid` ile geçici `2x2` VLM contact sheet birleştirme, geçici HTTP 429/502/503/504 ve zaman aşımı hatalarında üstel geri çekilme (exponential backoff + jitter), paralel VLM batch (`--vlm-workers 3`) ve kısmi batch koruması uygular. `--llm-provider gemini` ile Gemini API, `--no-llm` / `--llm-provider none` ile deterministik yerel mod desteklenir.
  - `--extract-frames` (veya `--mode visual-code`) ile bölüm ofsetli (`+4s`, bölümlü videolarda otomatik `10..16`, `>=30 dk` videolarda `20`'ye kadar; bölümsüzde süreye göre `10..16`, `--fast` ile `6` veya `--max-frames N`) ya da `--scene-detect` ile sahne değişimi algılamalı `.png` karelerini (`--frame-width`, varsayılan `1280`) paralel `ThreadPoolExecutor` (`--frame-workers 4`) ve disk önbelleğiyle `assets/<video_id>/` altına çıkarır, kayan pencereli dHash algısal tekilleştirme (`--dedup-window 4`, `--no-dedup-frames` ile kapatılabilir) uygular, konu içine tekil olarak gömer ve en alta katlanabilir tam zaman damgalı transkript (`--no-full-transcript` ile gizlenebilir) ekler.
- **Ön Kontrol (`--doctor`), Çapraz Sentez (`cross-video-synthesis.md`) & Kasa Önayarları:** `--doctor` ile `python`, `ffmpeg`, `ffprobe`, `yt-dlp`, `opencode`, API anahtarları, `faster_whisper` ve önbellek yazılabilirliği ağ çağrısı olmadan denetlenir. Çoklu videolarda `--workers 2` ile eşzamanlı işleme, `10+` videoda önbellekli Map-Reduce sentezi; `--vault-preset obsidian|bilig` ve `--vault-index` (Obsidian/Bilig kavram indeksi; `BILIG_VAULT_DIR` ile özelleştirilebilir) ile kasa kavramlarıyla eşleşen `[[wikilink]]` bağlantıları ve atomik yazım uygular.

## Hızlı Başlangıç (Sıfırdan Kurulum)

### 1. Depoyu Klonla ve Sanal Ortam Kur (Python 3.11+)

**Windows (PowerShell):**
```powershell
git clone https://github.com/ertunga2004/youtube-to-md.git
cd youtube-to-md
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Tüm özellikler (yt-dlp + MarkItDown + faster-whisper + av<19 + Gemini SDK)
pip install -e ".[all]"
# Veya yalnızca hızlı/deterministik altyazı modu için:
# pip install -e .
```

**macOS / Linux:**
```bash
git clone https://github.com/ertunga2004/youtube-to-md.git
cd youtube-to-md
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

### 2. Kare Çıkarımı İçin `ffmpeg` Kurulumu (Opsiyonel ama `--extract-frames` İçin Gerekli)

- **Windows:** `winget install Gyan.FFmpeg`
- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt install ffmpeg`

### 3. Çalışma Modunu Seç (3 Seçenek)

| Seçenek | Gereksinim | Komut / Kurulum | Ne Üretir? |
|---|---|---|---|
| **A. Sıfır Anahtar (Hızlı Yerel Mod)** | Ekstra API/CLI yok | `--no-llm` (veya hiçbir anahtar yoksa otomatik) | Altyazıdan bölüm/anahtar kelime özeti + tam zaman damgalı transkript (`~3–4s`) |
| **B. OpenCode + NVIDIA NIM *(Varsayılan AI)*** | Yerel `opencode` CLI + NVIDIA NIM API anahtarı | `npm i -g @opencode/cli` ve `.env` veya ortamda `NVIDIA_API_KEY` | Kare okuma (`nemotron-3.5-super-vl-120b`) + tam zaman çizelgesi sentezi (`nemotron-3-ultra-550b`) + inline PNG + Mermaid |
| **C. Google Gemini API** | `.env` içinde `GEMINI_API_KEY` | `.env.example` dosyasını `.env` yapıp `--llm-provider gemini` ekleyin | Doğrudan YouTube URL multimodal analiz (`gemini-4-hydrogen`) + kare çıkarımı |

> **İpucu:** Windows'ta hiç terminal komutu yazmadan denemek için [`baslaticilar/`](baslaticilar/README.md) klasöründeki `.cmd` dosyalarına (`convert-visual-code.cmd`, `convert-url.cmd`, `run-offline-tests.cmd`) çift tıklayabilirsiniz.

## Kullanım Örnekleri

```powershell
# Kurulum ve ortam ön kontrolü (ağ/LLM çağrısı yapmaz)
yt2md --doctor

# Tek video bilgi notu (otomatik altyazı/ses + OpenCode NVIDIA NIM varsayılan analiz; --llm-provider gemini opsiyonel)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode knowledge

# Zaman aralığı (--from / --to), odak sorusu (--why) ve 2x2 VLM contact sheet (--grid) ile teknik not
yt2md "https://www.youtube.com/watch?v=P8el5nP-pBA" --from 00:30 --to 05:00 --why "Sadece kurulum komutlarını çıkar" --grid --mode visual-code --extract-frames --skip-sponsors

# Yerel video/ses dosyası (.mp4/.mkv/.webm/.mov/.mp3/.wav/.m4a + yan .srt/.vtt veya faster-whisper)
yt2md "C:\videolar\ders.mp4" --mode visual-code --extract-frames --scene-detect

# Hızlı soğuk multimodal profil (--fast: 6 kare + VLM modeliyle hızlı sentez)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --extract-frames --fast --skip-sponsors

# Paralellik, kare genişliği, sahne algılama ve kayan pencere dHash ayarlarıyla özelleştirilmiş koşu
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --mode visual-code --max-frames 14 --frame-width 1280 --dedup-window 4 --frame-workers 4 --vlm-workers 3

# Gemini API ile analiz ve tam transkripti gizleme
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --llm-provider gemini --no-full-transcript

# Altyazısız videoda tüm metni sesten çıkarma (faster-whisper + dil tercihi)
yt2md "https://www.youtube.com/watch?v=VIDEO_ID" --transcript-backend whisper --whisper-model small --language tr

# Playlist veya &list= içeren URL'yi arşiv dosyasıyla artımlı/paralel işleme
yt2md "https://www.youtube.com/watch?v=VIDEO_ID&list=PL..." --expand-playlist --reverse-playlist --workers 2 --archive-file processed.txt --out-dir ./notes

# Obsidian kasasına doğrudan aktarım (kavram indeksinden otomatik wikilink eşleme)
yt2md "https://www.youtube.com/watch?v=aircAruvnKk" --vault-preset obsidian --vault-index ./vault/index.md --out-dir ./vault/Inbox --mode visual-code --extract-frames --skip-sponsors

# Çevrimdışı deterministik demo (fixture)
$env:PYTHONPATH="src"; py -3 -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo
```

## Testler

```powershell
$env:PYTHONPATH="src"; py -3 -m unittest discover -s tests -p "test_*.py" -v
```
