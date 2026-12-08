# Proof Status (`001-hybrid-yt-to-md`)

**Last Verified:** 2026-12-08 (Slice 5 built on top of `77932d5` / `086fb47`)

| Item | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Spec Kit (`spec.md`, `plan.md`, `tasks.md`) | Updated | Synced through Slice 5 (`README.md`, `tasks.md`, `PROOF_STATUS.md` updated 2026-12-08). |
| Python CLI (`src/youtube_to_md/`) | Implemented (Slices 1–5) | 11 modules covering URLs, metadata/playlist/SponsorBlock, atomic `.yt2md_cache/` + archive tracking, hybrid transcript (`yt-api`, `MarkItDown`, `faster-whisper`), resilient OpenCode NVIDIA NIM default (exponential backoff, parallel VLM/frames/videos), Gemini fallback, `ffmpeg` dHash dedup + keyframes, vault concept linking, and Map-Reduce. |
| Offline `unittest` Suite (`tests/test_*.py`) | Verified (38/38 OK) | `test_cli_offline.py` (6), `test_slice2_offline.py` (4), `test_slice3_offline.py` (6), `test_slice4_offline.py` (5), `test_slice5_offline.py` (17) — all pass on 2026-12-08 (`0.200s`–`0.212s`, exit code `0`). |
| Windows Launchers (`baslaticilar/*.cmd`) | Present & Documented | Includes `run-offline-tests.cmd`, `demo-fixture-run.cmd`, `convert-url.cmd`, and `convert-visual-code.cmd`. |
| Live Two-Video Synthesis (`youtube-transcript-api`) | Verified (2026-12-05) | `aircAruvnKk` + `IHZwWFHWa-w` produced 2 video notes + `cross-video-synthesis.md` with cross-video timestamp links. |
| Live Whisper Fallback | Verified (2026-12-06) | `jNQXAC9IVRw` transcribed via `faster-whisper` + 5 PNG keyframes extracted. |
| Live Slice 4 OpenCode NVIDIA NIM (`FLSmKg4qhlA`) | Verified (2026-12-08) | `FLSmKg4qhlA` ("Gemini ile Ajan Ekibi Nasıl Kurulur? (Antigravity)", `14:28`), 10 PNGs, Turkish prose + inline frames + `<details>` transcript. |
| Live Slice 5 Benchmark (`i4B--5r-K-4`, Fresh + Cached) | Verified (2026-12-08) | Avenox `i4B--5r-K-4` (`09:55`, 13 chapters) with `--mode visual-code --extract-frames --skip-sponsors`: **Run 1 (`--no-cache`)** exit `0`, `333.12s` (`meta/tx=3.6s`, `frames=100.0s`, `llm=229.3s`: `VLM 3/3` `53.3s`, `Synth` `176.0s`), SponsorBlock filtered `20` segments (`284 -> 264`) and skipped `01:24` sponsored chapter, `833` lines, `12` unique PNGs (`TOTAL_EMBEDS=12`, `UNIQUE_EMBEDS=12`). **Run 2 (disk PNG reuse + populating Slice 5 cache)** exit `0`, `333.42s` (`frames=0.7s`). **Run 3 (fully warm `--cache-dir .yt2md_cache`, sandboxed offline)** exit `0`, `1.22s` (**273x faster**; `meta/tx=0.0s`, `frames=0.9s`, `llm=0.0s`). |

## Explicitly Unverified / Open Items

- **Playlist batch & 10+ video Map-Reduce live E2E:** `expand_playlist_urls`, `--expand-playlist`, `--reverse-playlist`, `synthesize_videos_with_opencode`, and Gemini Map-Reduce are verified only in offline/mocked unit tests.
- **`--download-fallback` (Gemini Files API) live path:** Verified only via offline mock in `tests/test_slice3_offline.py`; not run live against an unlisted/private video.
- **Live `MarkItDown` fallback path:** Tested offline/mocked in `tests/test_slice2_offline.py`; live runs used `youtube-transcript-api` or `faster-whisper`.
- **GitHub repo visibility:** `origin` points to `https://github.com/ertunga2004/youtube-to-md.git`; public vs private visibility could not be queried from the sandboxed `gh` CLI.
