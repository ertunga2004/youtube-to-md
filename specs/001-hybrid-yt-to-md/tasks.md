# Tasks: Hybrid YouTube-to-Markdown (`001-hybrid-yt-to-md`)

## Slice 1: Deterministic CLI & Knowledge Notes (`274c3d3`)
- [x] **T-001**: Define `pyproject.toml` with `src/` layout, `yt2md` entry point, and core/optional dependencies (`youtube-transcript-api>=1.2.6`, `ai`, `media`, `whisper`, `all`).
- [x] **T-002**: Implement URL/ID parser and URL-file loader (`src/youtube_to_md/urls.py`).
- [x] **T-003**: Implement transcript/fixture provider (`src/youtube_to_md/transcript.py`) with documented `youtube-transcript-api` path and deterministic `--fixture-dir` path.
- [x] **T-004**: Implement UTF-8 Markdown knowledge note & cross-video synthesis formatter (`src/youtube_to_md/formatter.py`).
- [x] **T-005**: Implement CLI entry point (`src/youtube_to_md/cli.py`) supporting single URL, multiple URLs, `--url-file`, `--fixture-dir`, `--out-dir`, `--dry-run`.
- [x] **T-006**: Add deterministic local fixtures (`tests/fixtures/`) and offline `unittest` suite (`tests/test_cli_offline.py`, 6 tests).
- [x] **T-007**: Add ASCII double-click Windows launchers in `baslaticilar/` (`run-offline-tests.cmd`, `demo-fixture-run.cmd`, `convert-url.cmd`, `convert-visual-code.cmd`).
- [x] **T-008**: Run offline test suite and live CLI smoke test (verified 2025-12-05 on `aircAruvnKk` + `IHZwWFHWa-w`; 38/38 offline tests passing on 2026-12-08).

## Slice 2: Metadata, Cache, Hybrid Transcription, Gemini & Frames (`274c3d3`)
- [x] **T-101**: Playlist URL expansion via `yt-dlp --flat-playlist` and metadata/chapter extraction (`src/youtube_to_md/metadata.py`, `src/youtube_to_md/cache.py`). *(Code & offline tests done; live playlist batch E2E still open.)*
- [x] **T-102**: Multimodal analysis (`google-genai` Interactions API) & `visual-code` mode with `ffmpeg` PNG frame extraction (`src/youtube_to_md/analyzer.py`, `src/youtube_to_md/frames.py`).
- [x] **T-104**: Hybrid transcription fallback chain (`youtube-transcript-api` -> `MarkItDown` -> `faster-whisper` / Gemini audio in `src/youtube_to_md/audio_transcribe.py` + `tests/test_slice2_offline.py`, 4 tests).

## Slice 3: Vault Presets, Map-Reduce & Hotfixes (`4d14c1d`, `d4f99ca`, `fe57212`)
- [x] **T-103**: Map-Reduce synthesis for 10+ videos (8-video batches + reduce in `src/youtube_to_md/analyzer.py`, verified offline in `tests/test_slice3_offline.py`). *(Live 10+ video E2E still open.)*
- [x] **T-105**: `--vault-preset {none,obsidian,bilig}` and atomic writes (`write_note_atomic`), `.agents/skills/youtube-to-md/SKILL.md`, `baslaticilar/convert-visual-code.cmd`.
- [x] **T-106**: `--download-fallback` (Gemini Files API), `.env` loader, `--language`, fast `yt-dlp -g` + `ffmpeg -ss` stream-seek, 503 model fallback, Turkish stopwords, `--expand-playlist`, `--reverse-playlist` (`tests/test_slice3_offline.py`, 6 tests).

## Slice 4: OpenCode NVIDIA NIM Multimodal Pipeline & Turkish UX (`77932d5`)
- [x] **T-201**: Process-isolated OpenCode CLI runner pinned to NVIDIA NIM (`src/youtube_to_md/opencode_runner.py`).
- [x] **T-202**: Two-stage OpenCode analysis (`nemotron-3.5-super-vl-120b-a12b` VLM + `nemotron-3-ultra-550b-a55b` synthesis), `--llm-provider`, `--vlm-model`, `--synth-model`.
- [x] **T-203**: Smart `+4s` chapter settled offset & even sampling (`--max-frames`), inline frame dedup, Turkish ASCII `slugify_ascii()`, Turkish UI headings, `<details>` full transcript (`--no-full-transcript`), and `tests/test_slice4_offline.py` (5 tests).
- [x] **T-204**: Live Slice 4 E2E verification on OpenCode NVIDIA NIM (`FLSmKg4qhlA` and Avenox `i4B--5r-K-4` on 2026-12-08).

## Slice 5: Performance, Resilience, SponsorBlock, dHash & Vault Linking
- [x] **T-302**: Add HTTP 429/502/503/504/timeout exponential backoff+jitter retries in `src/youtube_to_md/opencode_runner.py`, partial VLM batch error isolation, and `synth_timeout=450` in `src/youtube_to_md/analyzer.py`.
- [x] **T-303**: Add thread-safe atomic `LocalCache.set_json`, fingerprinted cache keys (`compute_fingerprint`), Map-Reduce `_cross` caching, parallel `ffmpeg -ss` (`--frame-workers`) + disk PNG reuse, `stream_url` reuse (`_pick_720p_stream_url`), parallel VLM batching (`--vlm-workers`), bounded multi-video `--workers`, auto `--max-frames` (`10..16` for chapters), and `ffmpeg` 9x8 dHash frame deduplication (`deduplicate_frames`, `--no-dedup-frames`).
- [x] **T-305**: Add `--skip-sponsors` SponsorBlock integration (`--sponsorblock-mark`, `SponsorSegment` filtering in `metadata.py`, `transcript.py`, and `frames.py`).
- [x] **T-306**: Add incremental `--archive-file` (`load_archive_ids`/`append_archive_id`), `--vault-index` wikilink resolution (`load_vault_concepts`), inline frame embed deduplication (`deduplicate_inline_frame_embeds`), Turkish prose spacing cleanup (`clean_turkish_prose`), enhanced `--dry-run` summary, and 17 offline unit tests in `tests/test_slice5_offline.py`.

- [x] **T-307**: Live-verify Slice 5 benchmark (`i4B--5r-K-4` fresh `333.12s` with `--skip-sponsors`, disk-warm `frames=0.7s`, and fully cached re-run `1.22s` on 2026-12-08).

## Remaining Open Tasks
- [ ] **T-301**: Run live E2E acceptance for `--expand-playlist` / `--reverse-playlist` and 10+ video Map-Reduce synthesis.
- [ ] **T-304**: Live-verify `--download-fallback` (unlisted video) and `MarkItDown` fallback paths.
