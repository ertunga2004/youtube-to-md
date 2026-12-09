# Proof Status (`001-hybrid-yt-to-md`)

**Last Verified:** 2026-12-09 (Slices 1–6)

| Item | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Spec Kit (`spec.md`, `plan.md`, `tasks.md`) | Updated | Synced through Slice 6 (`PROOF_STATUS.md` and `tasks.md` updated 2026-12-09). |
| Python CLI (`src/youtube_to_md/`) | Implemented (Slices 1–6) | 11 modules covering URLs, metadata/playlist/SponsorBlock, atomic `.yt2md_cache/` + archive tracking, hybrid transcript (`yt-api`, `MarkItDown`, `faster-whisper`), resilient OpenCode NVIDIA NIM default (`--file` prompt transport >8000 chars, chronological chunk synthesis for long videos, exponential backoff, parallel VLM/frames/videos), Gemini fallback, `ffmpeg` dHash dedup + auto-scaled keyframes, vault concept linking, expanded TR stopwords, and Map-Reduce. |
| Offline `unittest` Suite (`tests/test_*.py`) | Verified (51/51 OK) | `test_cli_offline.py` (6), `test_slice2_offline.py` (4), `test_slice3_offline.py` (6), `test_slice4_offline.py` (5), `test_slice5_offline.py` (22), `test_slice6_long_video_offline.py` (8) — all pass on 2026-12-09 (`0.295s`–`0.318s`, exit code `0`). |
| Windows Launchers (`baslaticilar/*.cmd`) | Present & Documented | Includes `run-offline-tests.cmd`, `demo-fixture-run.cmd`, `convert-url.cmd`, and `convert-visual-code.cmd`. |
| Live Two-Video Synthesis (`youtube-transcript-api`) | Verified (2026-12-05) | `aircAruvnKk` + `IHZwWFHWa-w` produced 2 video notes + `cross-video-synthesis.md` with cross-video timestamp links. |
| Live Whisper Fallback | Verified (2026-12-06) | `jNQXAC9IVRw` transcribed via `faster-whisper` + 5 PNG keyframes extracted. |
| Live Slice 4 OpenCode NVIDIA NIM (`FLSmKg4qhlA`) | Verified (2026-12-08) | `FLSmKg4qhlA` ("Gemini ile Ajan Ekibi Nasıl Kurulur? (Antigravity)", `14:28`), 10 PNGs, Turkish prose + inline frames + `<details>` transcript. |
| Live Slice 5 Benchmark (`i4B--5r-K-4`, Fresh + Cached) | Verified (2026-12-08) | Avenox `i4B--5r-K-4` (`09:55`, 13 chapters) with `--mode visual-code --extract-frames --skip-sponsors`: **Run 1 (`--no-cache`)** exit `0`, `333.12s` (`meta/tx=3.6s`, `frames=100.0s`, `llm=229.3s`), SponsorBlock filtered `20` segments (`284 -> 264`), `833` lines, `12` unique PNGs. **Run 2** exit `0`, `333.42s` (`frames=0.7s`). **Run 3 (warm cache, sandboxed)** exit `0`, `1.22s` (**273x faster**). |
| Live Slice 6 Multi-Video Pack (`avenox-test-pack1`, 3 videos) | Verified (2026-12-09) | `kZBPF7s0NSc` (`21:03`), `44DlRSgMlsg`, `rPlNCav-MmY` with `--mode visual-code --extract-frames --skip-sponsors --workers 2`: exit `0`, `433.85s` (`3 succeeded, 0 failed`), zero `[WinError 206]`. `kZBPF7s0NSc` finished via `--file` prompt transport in `275.7s` (`1,008` lines, `85,360` bytes, `26` `###` subsections across all `27` chapters, `16/16` unique PNGs); `44DlRSgMlsg` (`105.7s`, `481` lines, `13/13` PNGs); `rPlNCav-MmY` (`110.5s`, `466` lines, `13/13` PNGs); `cross-video-synthesis.md` (`265` lines, `23,461` bytes, clean Turkish Shared Topics without filler stopwords). |
| Live Slice 6 Long-Video Stress Test (`BAn-6Cu-cCM`, `37:41`) | Verified (2026-12-09) | `BAn-6Cu-cCM` (`37:41`) with `--mode visual-code --extract-frames --skip-sponsors`: exit `0`, `523.18s` (`meta/tx=4.7s`, `frames=186.5s`, `llm=331.8s`; `VLM 4/4` `75.3s`, `Chunked Synth (3 chunks)` `256.4s` for `57,342` chars; SponsorBlock filtered `82` segments). Output: `1,301` lines (`133,817` bytes), `20` sequentially renumbered `### 1.`..`### 20.` subsections covering through `35:36`–`37:41`, `16/16` unique PNGs (`14` inline + `2` gallery), zero `.yt2md_prompt_*.md` leftovers. |

## Explicitly Unverified / Open Items

- **Playlist batch & 10+ video Map-Reduce live E2E:** `expand_playlist_urls`, `--expand-playlist`, `--reverse-playlist`, `synthesize_videos_with_opencode`, and Gemini Map-Reduce are verified only in offline/mocked unit tests.
- **`--download-fallback` (Gemini Files API) live path:** Verified only via offline mock in `tests/test_slice3_offline.py`; not run live against an unlisted/private video.
- **Live `MarkItDown` fallback path:** Tested offline/mocked in `tests/test_slice2_offline.py`; live runs used `youtube-transcript-api` or `faster-whisper`.
- **GitHub repo visibility:** `origin` points to `https://github.com/ertunga2004/youtube-to-md.git`; public vs private visibility could not be queried from the sandboxed `gh` CLI.
