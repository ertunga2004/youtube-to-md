# Geliştirme Planı (`youtube-to-md`)

## Faz 0: Keşif ve Doğrulama (PoC)
- [ ] Python 3.12+ sanal ortamı (`uv`) kurulumu: `markitdown[youtube-transcription]`, `google-genai`, `yt-dlp`, `pydantic`, `typer`, `rich`.
- [ ] Tek bir teknik video üzerinde iki yaklaşımın çıktısını yan yana kıyaslama:
  - Yalnızca `markitdown` çıktısı
  - Yalnızca `gemini-api` YouTube URL analizi
  - Hibrit (MarkItDown transkript + Gemini görsel/yapısal analiz) çıktısı
- [ ] `gemini-api` CLI ile hızlı prompt şablonlarının test edilmesi.

## Faz 1: Çekirdek CLI ve Tek Video Hibrit Pipeline (MVP)
- [ ] `yt2md` CLI iskeleti (`typer` tabanlı: `yt2md convert <url> --mode knowledge`).
- [ ] **Katman 0 (`metadata.py`):** Video başlığı, kanal, süre ve bölümlerin çekilmesi.
- [ ] **Katman 1 (`transcript.py`):** MarkItDown entegrasyonu, hata yakalama ve yerel JSON/MD önbellekleme.
- [ ] **Katman 2 (`analyzer.py`):** `google-genai` Interactions API ile mod bazlı (`knowledge`, `visual-code`, `summary`) yapılandırılmış çıkarım.
- [ ] **Çıktı Yazıcı (`formatter.py`):** YAML frontmatter + zaman damgalı Markdown üretimi.

## Faz 2: Çoklu Video ve Playlist Sentezi
- [ ] Çoklu URL ve YouTube Playlist çözümleme (`yt-dlp --flat-playlist`).
- [ ] **Doğrudan Çoklu Analiz (2–10 video):** Tek API isteğinde çapraz karşılaştırma ve ortak sentez üretimi.
- [ ] **Map-Reduce Motoru (10+ video):** Paralel video çıkarımı + üst seviye sentez raporu + kaynak videolara backlink.
- [ ] Maliyet / süre tahmini (`dry-run` modu: işlem öncesi toplam video dakikası ve tahmini strateji raporu).

## Faz 3: Bilgi Kasası (Vault / Obsidian) Entegrasyonu
- [ ] Çıktı şablonlarının özelleştirilebilmesi (Jinja2 veya YAML şablonları).
- [ ] Kavram çıkarımı ve otomatik `tags` / `related` önerisi.
- [ ] `c:\bilig` gibi harici bir Obsidian kasasına doğrudan çıktı yönlendirme (`--out-dir` + atomik dosya yazımı).

## Faz 4: İleri Yetenekler (Opsiyonel)
- [ ] **Private/Unlisted Fallback:** `yt-dlp` + Gemini File API (`files.upload`) desteği.
- [ ] **MCP Server / Skill:** Antigravity veya diğer ajanların doğrudan `yt2md` aracını çağırabilmesi.
- [ ] **Web / TUI Arayüzü:** Sürükle-bırak URL listesi ve canlı ilerleme takibi.
