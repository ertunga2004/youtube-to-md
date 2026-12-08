# Geliştirme Planı (`youtube-to-md`)

**Durum:** Slice 1–4 Tamamlandı (`77932d5`, 2026-12-08) — 21/21 çevrimdışı test yeşil, tek video canlı OpenCode NVIDIA NIM uçtan uca doğrulandı.

## Faz 0: Keşif ve Doğrulama (PoC)
- [x] Python 3.11+ sanal ortamı (`.venv`) kurulumu: `youtube-transcript-api>=1.2.6`, `markitdown[youtube-transcription]`, `google-genai`, `yt-dlp`, `faster-whisper`.
- [x] Tek teknik video üzerinde deterministik transkript, `faster-whisper`, Gemini ve OpenCode NVIDIA NIM yaklaşımlarının kıyaslanması.

## Faz 1: Çekirdek CLI ve Tek Video Hibrit Pipeline (Slice 1–2)
- [x] `yt2md` CLI (`argparse` tabanlı: `yt2md <url> --mode knowledge|transcript|visual-code`).
- [x] **Katman 0 (`metadata.py`, `urls.py`, `cache.py`):** Video başlığı, kanal, süre, bölümler ve `.yt2md_cache/` yerel JSON önbellekleme.
- [x] **Katman 1 (`transcript.py`, `audio_transcribe.py`):** `youtube-transcript-api` -> `MarkItDown` -> `faster-whisper` / Gemini audio yedek zinciri.
- [x] **Katman 2 (`analyzer.py`, `frames.py`):** `google-genai` Interactions API (503 yedekli) + `yt-dlp -g` akıştan hızlı `ffmpeg -ss` kare çıkarımı.
- [x] **Çıktı Yazıcı (`formatter.py`):** YAML frontmatter + tıklanabilir zaman damgalı Markdown üretimi.

## Faz 2: Çoklu Video, Kasa Entegrasyonu ve OpenCode NIM (Slice 3–4)
- [x] Çoklu URL ve YouTube Playlist çözümleme (`yt-dlp --flat-playlist`, `--expand-playlist`, `--reverse-playlist`).
- [x] **Doğrudan Çoklu Analiz (2–10 video) & Map-Reduce Motoru (10+ video):** 8'li batch map + final reduce (`synthesize_videos_with_opencode` & `synthesize_videos_with_gemini`).
- [x] **Kasa Önayarları (`--vault-preset bilig|obsidian`):** YAML `tags`/`kind`/`source_type`/`visibility`, `[[wikilink]]`, atomik dosya yazımı (`write_note_atomic`).
- [x] **Private/Unlisted Fallback:** `--download-fallback` ile geçici `yt-dlp` indirme + Gemini Files API (`_analyze_via_file_upload`).
- [x] **Agent Skill & Başlatıcılar:** `.agents/skills/youtube-to-md/SKILL.md` ve `baslaticilar/*.cmd`.
- [x] **Slice 4 — OpenCode NVIDIA NIM + Türkçe Kalite İyileştirmeleri (`opencode_runner.py`):**
  - İzole OpenCode CLI çalıştırıcısı (`nemotron-3.5-super-vl-120b-a12b` kare okuma + `nemotron-3-ultra-550b-a55b` tam zaman çizelgesi sentezi).
  - Akıllı `+4s` bölüm ofsetli kare seçimi (`--max-frames`), konu içi gömülü görseller + alt galeri tekilleştirme, katlanabilir `<details>` tam transkript, Türkçe ASCII slug ve dil kilidi.
- [ ] **Açık Doğrulama — Playlist / 10+ Video Canlı E2E:** Çoklu playlist genişletme ve Map-Reduce sentezinin canlı koşuyla doğrulanması.

## Faz 3: Dayanıklılık ve Performans İyileştirmeleri (Sıradaki)
- [ ] **NIM Rate-Limit & Dayanıklılık:** `opencode_runner.py` için HTTP 429 / geçici hata durumlarında üstel geri çekilme (exponential backoff + jitter).
- [ ] **Paralellik & Önbellek:** Eşzamanlı kare çıkarımı (`ThreadPoolExecutor`), paralel VLM batch çağrıları, görsel yeniden boyutlandırma ve çıkarılan karelerin yeniden kullanım önbelleği.
- [ ] **Kare Seçimi & Metin Doğrulama:** Sahne değişim algılama / algısal tekilleştirme ve LLM çıktı dil/biçim kontrolü.

## Faz 4: İleri Yetenekler (Opsiyonel)
- [ ] **Maliyet / Süre Tahmini (`--dry-run` geliştirme):** İşlem öncesi toplam video dakikası ve tahmini strateji/maliyet raporu.
- [ ] **Özel Çıktı Şablonları:** Jinja2 veya YAML tabanlı kullanıcı şablonları.
- [ ] **MCP Server & Web / TUI Arayüzü:** Doğrudan MCP araç sunucusu veya etkileşimli arayüz.
