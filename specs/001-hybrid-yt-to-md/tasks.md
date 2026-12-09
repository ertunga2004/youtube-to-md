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

## Slice 6: Long-Video Prompt Transport, Chronological Chunking & TR Stopwords
- [x] **T-401**: Add `--file` prompt transport (`.yt2md_prompt_*.md` inside `cwd` with `finally:` cleanup) when `len(prompt) > 8000` in `src/youtube_to_md/opencode_runner.py` (eliminates Windows `[WinError 206]`).
- [x] **T-402**: Add chronological chunked synthesis (`_split_segments_into_chunks`, `_renumber_markdown_subsections`, `_partition_visual_notes`, per-chunk `opencode_chunk_*` caching, `synth_timeout=600`, timeline-wide `tx_fp`) in `src/youtube_to_md/analyzer.py`, plus duration-scaled auto `--max-frames` (up to `20` for `>= 1800s`) in `src/youtube_to_md/cli.py`.
- [x] **T-403**: Expand Turkish conversational filler `_STOPWORDS` (70 words) in `src/youtube_to_md/formatter.py` and add 8 offline tests in `tests/test_slice6_long_video_offline.py` (`51/51` offline tests passing on 2026-12-09).
- [x] **T-404**: Live-verify Slice 6 on `avenox-test-pack1` (`kZBPF7s0NSc` `21:03` + `44DlRSgMlsg` + `rPlNCav-MmY` in `433.85s`, `3/3` succeeded) and 37-min stress test `BAn-6Cu-cCM` (`37:41`, 3 chunks in `523.18s`, `1,301` lines, `20` subsections, `16/16` unique PNGs).

## Slice 7: Doctor, Local Media, Timecode Windowing, Focus Lens (`--why`), Scene Detect & Contact Sheets
- [x] **T-501**: Pin `"av<19"` in `pyproject.toml` (`whisper`, `all`); add `LOCAL_*_EXTENSIONS`, local `VideoTarget`, and `parse_timecode` in `src/youtube_to_md/urls.py`; add `probe_local_media_metadata` in `src/youtube_to_md/metadata.py`.
- [x] **T-502**: Add `frame_width`, `dedup_window=4`, `detect_scene_timestamps`, windowed `select_target_keyframes`, `local_media_path`/`scene_detect` in `extract_video_frames`, and pure-`ffmpeg` `build_vlm_contact_sheets` in `src/youtube_to_md/frames.py`.
- [x] **T-503**: Add `filter_segments_by_window`, `parse_sidecar_subtitles`, and `fetch_local_transcript` in `src/youtube_to_md/transcript.py`; add `overlap_seconds` (`15s` chunk overlap), `focus_why` (`--why` + `why_fp` cache keys), and `use_grid` (`--grid` with `finally:` cleanup) in `src/youtube_to_md/analyzer.py`.
- [x] **T-504**: Add `--doctor` (`run_doctor`), `--from`, `--to`, `--why`, `--frame-width`, `--dedup-window`, `--scene-detect`, and `--grid` in `src/youtube_to_md/cli.py`, update `README.md`, and add 13 offline tests in `tests/test_slice7_offline.py` (`64/64` offline tests passing on 2026-12-09).
- [x] **T-505**: Live-verify Slice 7 on `P8el5nP-pBA` (`--from 00:30 --to 05:00 --why ... --grid` in `306.48s`, `275` lines, `10/10` unique PNGs, zero grid/prompt leftovers) and synthetic 12s `.mp4`/`.srt` `--scene-detect` E2E (`45.37s`, `59` lines, `2/2` PNGs).

## Remaining Open Tasks
- [ ] **T-301**: Run live E2E acceptance for `--expand-playlist` / `--reverse-playlist` and 10+ video Map-Reduce synthesis.
- [ ] **T-304**: Live-verify `--download-fallback` (unlisted video) and `MarkItDown` fallback paths.
