# Sistem Mimarisi (`youtube-to-md`)

## 1. Genel Bakış

Sistem, hız ve kesinlik için **deterministik çıkarım (MarkItDown + `yt-dlp`)** ile derin anlama ve görsel analiz için **multimodal LLM (Gemini Interactions API)** katmanlarını birleştiren 3 aşamalı bir pipeline olarak tasarlanmıştır.

```mermaid
flowchart TD
    IN["Girdi: 1..N YouTube URL veya Playlist URL"] --> META["Katman 0: Metadata & Playlist Çözümleyici (yt-dlp)"]
    META --> L1["Katman 1: Deterministik Transkript (MarkItDown)"]
    L1 -->|Altyazı Var| CACHE["Yerel Önbellek (raw_transcript + metadata)"]
    L1 -->|Altyazı Yok / 429 Hatası| L2
    CACHE --> L2["Katman 2: Multimodal Analiz (Gemini Interactions API)"]
    L2 -->|Tek/Çoklu Video + Grounded Prompt| SYNTH["Katman 3: Sentez & Markdown Şablon Motoru"]
    SYNTH --> OUT["Çıktı: Obsidian/Vault Uyumlu .md Dosyaları"]
```

## 2. Katman Sorumlulukları

### Katman 0: Metadata & Girdi Çözümleyici
- Tek video URL (`watch?v=`, `youtu.be/`, `shorts/`), virgülle ayrılmış çoklu URL veya Playlist URL'lerini normalize eder.
- `yt-dlp --dump-json --skip-download` (veya hafif API) ile video başlığı, kanal adı, yayın tarihi, süre, açıklama ve varsa YouTube bölüm (chapter) zaman damgalarını alır.
- Çıktı klasöründe dosya çakışmasını önlemek için ASCII slug üretir (`YYYY-MM-DD-video-basligi.md`).

### Katman 1: Deterministik Transkript (`markitdown[youtube-transcription]`)
- `MarkItDown().convert(url)` çağrısı ile altyazı/transkript metnini sıfır LLM maliyetiyle çeker.
- **Neden gerekli?**
  - Sadece ham metin gerektiğinde Gemini kotasını tüketmez.
  - Gemini analizine **grounding (dayanak)** verisi olarak verildiğinde özel isimlerin, terimlerin ve sayıların yanlış yazılma riskini azaltır.
- **Hata Yönetimi:** Altyazı kapalıysa veya YouTube HTTP 429 rate-limit dönerse akışı kesmez; durumu `transcript_status: unavailable` olarak işaretleyip doğrudan Katman 2'ye devreder.

### Katman 2: Multimodal Analiz (`google-genai` Interactions API)
- **Doğrudan YouTube URL Desteği:**
  ```python
  client.interactions.create(
      model="gemini-4-hydrogen", # veya karmaşık sentezlerde gemini-4-neon
      input=[
          {"type": "text", "text": prompt},
          {"type": "video", "uri": youtube_url},
      ],
  )
  ```
- **Model Seçim Stratejisi:**
  - Varsayılan / hızlı analiz: `gemini-4-hydrogen`
  - Çoklu video derin sentez / teknik kod çıkarımı: `gemini-4-neon`
- **Görsel-İşitsel Çıkarım:**
  - Ekranda gösterilen kod parçalarını, terminal çıktılarını, slayt başlıklarını, tabloları ve diyagramları (Mermaid formatına çevirerek) yakalar.
  - Her ana fikri `[MM:SS]` zaman damgası ile bağlar.

### Katman 3: Çoklu Video Sentez & Şablon Motoru
- **Mod A — Doğrudan Çoklu Girdi (2–10 Public Video):** Gemini 2.5+ ve 4 serisi modeller tek istekte en fazla **10 YouTube videosunu** doğrudan kabul eder. Kısa/orta uzunluktaki videolar (ör. toplam < 2 saat) tek çağrıda karşılaştırılarak sentezlenir.
- **Mod B — Map-Reduce (10+ Video veya Uzun Videolar):**
  1. *Map:* Her video ayrı ayrı yapılandırılmış ara JSON/MD bilgi birimine dönüştürülür ve diske önbelleklenir.
  2. *Reduce:* Ara çıktılar birleştirilerek tek bir çapraz sentez raporu (ortak temalar, farklı yaklaşımlar, adım adım öğrenme haritası, kavram sözlüğü) üretilir.
- **Markdown Format Standardı:**
  - YAML Frontmatter (`title`, `source_urls`, `channels`, `duration`, `mode`, `created_at`, `tags`).
  - İsteğe bağlı Obsidian wikilink/callouts desteği.

## 3. Bilinen Sınırlar ve Çözüm Yolları

| Sınır / Risk | Teknik Neden | Mimari Çözüm |
| :--- | :--- | :--- |
| **Private / Unlisted Videolar** | Gemini YouTube URL özelliği yalnızca **public** videoları destekler. | Opsiyonel `--download-fallback`: `yt-dlp` ile geçici indirip Gemini **File API** (`client.files.upload`) üzerinden analiz etme. |
| **Free Tier Günlük Limit** | Ücretsiz katmanda günde en fazla **8 saat** YouTube video işleme sınırı vardır. | Toplam video süresini önceden hesaplayıp uyarma; Katman 1 transkript varsa `transcript-only` moduna düşebilme. |
| **10 Video / İstek Sınırı** | Tek API isteğinde en fazla 10 video URI gönderilebilir. | 10 üzeri videolarda otomatik Map-Reduce moduna geçiş. |
| **YouTube HTTP 429 (MarkItDown)** | Ardışık hızlı transkript istekleri IP engeline takılabilir. | İstekler arası jitter'lı bekleme + başarısızlıkta Gemini URL moduna otomatik geçiş. |
