# Proof Status (`001-hybrid-yt-to-md`)

| Item | Status | Notes |
| :--- | :--- | :--- |
| Spec Kit (`constitution.md`, `plan.md`, `tasks.md`) | Written | Preserves existing `README.md`, `PLAN.md`, `ARCHITECTURE.md`, `spec.md`. |
| Python CLI (`src/youtube_to_md/`) | Written | Uses stdlib + `youtube-transcript-api` (optional in fixture mode). |
| Deterministic Fixtures & Offline Tests | Written | `tests/fixtures/` + `tests/test_cli_offline.py` (`unittest`). |
| Windows Launchers (`baslaticilar/`) | Written | ASCII `.cmd` files + `README.md`. |
| Test Execution (`unittest` / `yt2md`) | Verified by Codex (6/6) | Terminal blocked in worker environment; exact commands provided to PM Codex. |
| Live YouTube Network Fetch | Verified by Codex | Documented `YouTubeTranscriptApi().fetch(video_id)` path; not executed live. |

## Codex acceptance (2026-12-05)

- Windows offline-test launcher passed all 6 tests with exit code 0.
- Interactive URL dry run parsed a URL with a timestamp parameter.
- Live two-video acceptance passed with youtube-transcript-api 1.2.6. The CLI wrote 3 Markdown files, and each of 8 shared topics links to both source videos. [Acceptance synthesis](../../output-acceptance/2026-12-05-232222/cross-video-synthesis.md)

