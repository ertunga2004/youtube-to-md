---
name: youtube-to-md
description: Convert YouTube videos or playlists into structured UTF-8 Markdown knowledge notes with Whisper/MarkItDown transcripts, OpenCode NVIDIA NIM default (or optional Gemini) multimodal visual/code analysis, and ffmpeg PNG frames.
---

# `youtube-to-md` (`yt2md`) Agent Skill

Use `C:\dev\youtube-to-md\.venv\Scripts\yt2md.exe` (or `python -m youtube_to_md.cli`) to convert public or unlisted YouTube videos and playlists into structured Markdown.

## Common Commands

```powershell
# Standard knowledge note
yt2md "<URL>" --mode knowledge

# Visual + code + Mermaid + PNG screenshots
yt2md "<URL>" --mode visual-code --extract-frames

# Force local faster-whisper audio transcription (no captions / full audio)
yt2md "<URL>" --transcript-backend whisper --whisper-model small

# Save directly into Bilig vault inbox with Obsidian/Bilig frontmatter
yt2md "<URL>" --vault-preset bilig --mode visual-code --extract-frames

# Dry-run playlist or URL validation
yt2md "<PLAYLIST_OR_URL>" --dry-run
```

## Notes
- Defaults to `--llm-provider opencode` using NVIDIA NIM (`nemotron-3.5-super-vl-120b-a12b` + `nemotron-3-ultra-550b-a55b`); pass `--llm-provider gemini` (requires `GEMINI_API_KEY`) or `--no-llm` for zero-LLM deterministic output.
- Requires `ffmpeg` on `PATH` for `--extract-frames` and optimal `faster-whisper` audio decoding.
