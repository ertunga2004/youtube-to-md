# Proof Status (`001-hybrid-yt-to-md`)

**Last Verified:** 2026-12-08 (HEAD `77932d548440c0bf57ddafbb1f458188212d4825`)

| Item | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Spec Kit (`spec.md`, `plan.md`, `tasks.md`) | Updated | Synced to Slices 1–4 state (`77932d5`). |
| Python CLI (`src/youtube_to_md/`) | Implemented (Slices 1–4) | 11 modules covering URLs, metadata/playlist, `.yt2md_cache/`, hybrid transcript (`yt-api`, `MarkItDown`, `faster-whisper`), OpenCode NVIDIA NIM default, Gemini fallback, `ffmpeg` keyframes, vault presets, and Map-Reduce. |
| Offline `unittest` Suite (`tests/test_*.py`) | Verified (21/21 OK) | `test_cli_offline.py` (6), `test_slice2_offline.py` (4), `test_slice3_offline.py` (6), `test_slice4_offline.py` (5) — all pass on 2026-12-08 (`0.103s`–`0.355s`). |
| Windows Launchers (`baslaticilar/*.cmd`) | Present & Documented | Includes `run-offline-tests.cmd`, `demo-fixture-run.cmd`, `convert-url.cmd`, and `convert-visual-code.cmd`. |
| Live Two-Video Synthesis (`youtube-transcript-api`) | Verified (2026-12-05) | `aircAruvnKk` + `IHZwWFHWa-w` produced 2 video notes + `cross-video-synthesis.md` with cross-video timestamp links. |
| Live Whisper Fallback | Verified (2026-12-06) | `jNQXAC9IVRw` transcribed via `faster-whisper` + 5 PNG keyframes extracted. |
| Live Slice 4 OpenCode NVIDIA NIM (`FLSmKg4qhlA`) | Verified (2026-12-08) | `FLSmKg4qhlA` ("Gemini ile Ajan Ekibi Nasıl Kurulur? (Antigravity)", `14:28`), 10 PNGs, Turkish prose + inline frames + `<details>` transcript. |
| Live Slice 4 OpenCode NVIDIA NIM (`i4B--5r-K-4`) | Verified (2026-12-08) | Fresh Avenox video ("Claude Code'u Hiç Kapanmayacak Şekilde Kurdum", `09:55`, 13 chapters), `316.37s`, exit `0`, `757` lines, `10` PNGs (`214,151`–`462,647` bytes), `nemotron-3.5-super-vl-120b-a12b + nemotron-3-ultra-550b-a55b`. |

## Explicitly Unverified / Open Items

- **Playlist batch & 10+ video Map-Reduce live E2E:** `expand_playlist_urls`, `--expand-playlist`, `--reverse-playlist`, `synthesize_videos_with_opencode`, and Gemini Map-Reduce are verified only in offline/mocked unit tests.
- **NVIDIA NIM 429 / rate-limit resilience:** `opencode_runner.py` currently lacks retry/backoff on HTTP 429 or transient NIM errors (only `synth_model` -> `vlm_model` fallback in `analyzer.py`).
- **`--download-fallback` (Gemini Files API) live path:** Verified only via offline mock in `tests/test_slice3_offline.py`; not run live against an unlisted/private video.
- **Live `MarkItDown` fallback path:** Tested offline/mocked in `tests/test_slice2_offline.py`; live runs used `youtube-transcript-api` or `faster-whisper`.
- **GitHub repo visibility:** `origin` points to `https://github.com/ertunga2004/youtube-to-md.git` (`main` synced at `77932d5`); public vs private visibility could not be queried from the sandboxed `gh` CLI.
