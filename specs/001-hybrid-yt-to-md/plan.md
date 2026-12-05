# Implementation Plan: Hybrid YouTube-to-Markdown (`001-hybrid-yt-to-md`)

**Status:** Slice 1 Implemented (Offline-Verified Design; Pending Codex Test Run)  
**Date:** 2026-12-05

## 1. Slice 1 Scope (Implemented Now)
- **CLI (`yt2md`)**: Accepts one or more public YouTube URLs or a URL file (`--url-file`), `--fixture-dir` for deterministic offline execution, `--out-dir`, and `--dry-run`.
- **URL Normalization**: Supports `watch?v=`, `youtu.be/`, `shorts/`, and plain 11-char video IDs.
- **Real Transcript Path**: Uses `youtube-transcript-api` (`YouTubeTranscriptApi().fetch(video_id)`) as the documented, zero-cost transcript provider when not running in fixture mode.
- **Knowledge Note Formatter**: Produces UTF-8 Markdown with YAML frontmatter (`title`, `url`, `video_id`, `channel`, `duration`, `transcript_status`, `generated_at`), structured sections, and clickable YouTube timestamps (`[MM:SS](https://www.youtube.com/watch?v=ID&t=123s)`).
- **Cross-Video Synthesis Note**: Generates `cross-video-synthesis.md` summarizing processed/failed videos, shared themes/keywords, and links to individual notes.
- **Partial-Failure Handling**: Continues processing remaining URLs if one fails, recording errors in the cross-video note and returning a non-zero exit code only if all fail (or partial-failure flag if requested).

## 2. Separate Roadmap: Visual & Playlist Features (Future Slices)
- **Playlist Resolution**: `yt-dlp --flat-playlist` expansion for playlist URLs.
- **Visual-Code & Multimodal Fallback**: `google-genai` integration for videos without transcripts or with slides/code/diagrams. Model IDs and limits will be configured dynamically from official Gemini API docs at implementation time.
- **Map-Reduce for 10+ Videos**: Chunked per-video summaries followed by LLM-backed cross-video synthesis.
