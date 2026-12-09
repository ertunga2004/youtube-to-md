# Implementation Plan: Hybrid YouTube-to-Markdown (`001-hybrid-yt-to-md`)

**Status:** Slices 1–4 Implemented (2026-12-08; 21/21 offline tests passing, live Slice 4 single-video E2E verified)  
**Date:** 2026-12-08

## 1. Delivered Scope (Slices 1–4)

### Slice 1 — Deterministic CLI & Knowledge Notes (`274c3d3`)
- **CLI (`yt2md`):** Accepts YouTube URLs/IDs, `--url-file`, `--fixture-dir`, `--out-dir`, `--mode`, `--dry-run`, `--prompt-url`.
- **URL Normalization (`urls.py`):** Supports `watch?v=`, `youtu.be/`, `shorts/`, `embed/`, `live/`, and 11-char IDs.
- **Transcript & Synthesis (`transcript.py`, `formatter.py`):** `youtube-transcript-api` live fetch, deterministic local fixtures, YAML frontmatter, clickable `[MM:SS](...&t=...s)` links, `cross-video-synthesis.md`, and partial-failure continuation.

### Slice 2 — Metadata, Cache, Hybrid Whisper/MarkItDown, Gemini & Frames (`274c3d3`)
- **Metadata & Playlist (`metadata.py`):** `yt-dlp --dump-json` metadata/chapters and `--flat-playlist` expansion.
- **Local Cache (`cache.py`):** Per-video JSON artifacts under `.yt2md_cache/<video_id>/`.
- **Hybrid Transcription (`transcript.py`, `audio_transcribe.py`):** `yt-api` -> `markitdown` -> `faster-whisper` (+ Gemini audio fallback).
- **Multimodal & Frames (`analyzer.py`, `frames.py`):** `google-genai` Interactions API analysis + `ffmpeg` PNG extraction.

### Slice 3 — Vault Presets, Map-Reduce, Download Fallback & Hotfixes (`4d14c1d`, `d4f99ca`, `fe57212`)
- **Vault Integration:** `--vault-preset {none,obsidian,bilig}`, atomic file writes (`write_note_atomic`), Bilig inbox path default, `[[wikilinks]]`, timestamped cross-video filenames.
- **10+ Video Map-Reduce:** Batched map (`8` videos/batch) + final reduce synthesis.
- **Resilience & Language:** `.env` loader, `--download-fallback` via Gemini Files API, fast `yt-dlp -g` stream-seek frame extraction, 503 Gemini retry/model fallback, `--language`, `detect_primary_language()`, expanded Turkish stopwords, `--expand-playlist`, `--reverse-playlist`.

### Slice 4 — OpenCode NVIDIA NIM Multimodal Pipeline & Turkish UX (`77932d5`)
- **OpenCode Runner (`opencode_runner.py`):** Process-isolated native `opencode.exe` runner (`OPENCODE_PURE=1`, `stdin=DEVNULL`, tools/MCP/skills denied, pinned to NVIDIA NIM `https://integrate.api.nvidia.com/v1`, `nvidia/*` allowlist).
- **Two-Stage Multimodal Analysis:** Default `--llm-provider opencode` using `nvidia/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (VLM, updated from `nemotron-3.5-super-vl-120b-a12b` after 2026-12-09 OCR/speed benchmark; batches of 4 PNGs) + `nvidia/nvidia/nemotron-3-ultra-550b-a55b` (full-timeline synthesis + tags, fallback to VLM model).
- **Visual & Formatting Polish:** Smart `+4s` chapter settled offset + even sampling (`--max-frames 10`), Turkish ASCII transliteration in `slugify_ascii()`, Turkish UI headings, inline image deduplication against bottom gallery, and collapsible `<details>` full transcript (`--no-full-transcript`).

## 2. Remaining Open Work
- **Live Playlist & Map-Reduce E2E:** Run live acceptance on `--expand-playlist` / `--reverse-playlist` and a 10+ video batch.
- **NIM Rate-Limit Resilience & Performance:** Add 429 exponential backoff/jitter in `opencode_runner.py`, concurrent frame extraction / VLM batching, and extracted frame caching.
- **Live Fallback Verification:** Live E2E checks for `--download-fallback` (unlisted video) and `MarkItDown` fallback path.
