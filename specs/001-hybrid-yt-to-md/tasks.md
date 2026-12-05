# Tasks: Hybrid YouTube-to-Markdown (`001-hybrid-yt-to-md`)

## Slice 1: Deterministic CLI & Knowledge Notes
- [x] **T-001**: Define `pyproject.toml` with `src/` layout, `yt2md` entry point, and minimal dependencies (`youtube-transcript-api`).
- [x] **T-002**: Implement URL/ID parser and URL-file loader (`src/youtube_to_md/urls.py`).
- [x] **T-003**: Implement transcript/fixture provider (`src/youtube_to_md/transcript.py`) with documented `youtube-transcript-api` path and deterministic `--fixture-dir` path.
- [x] **T-004**: Implement UTF-8 Markdown knowledge note & cross-video synthesis formatter (`src/youtube_to_md/formatter.py`).
- [x] **T-005**: Implement CLI entry point (`src/youtube_to_md/cli.py`) supporting single URL, multiple URLs, `--url-file`, `--fixture-dir`, `--out-dir`, `--dry-run`.
- [x] **T-006**: Add deterministic local fixtures (`tests/fixtures/`) and offline `unittest` suite (`tests/test_cli_offline.py`) covering single, multiple, and partial-failure scenarios.
- [x] **T-007**: Add ASCII double-click Windows launchers in `baslaticilar/` (updated to prefer `.venv\Scripts\python.exe` and read URL inside Python via `--prompt-url`).
- [ ] **T-008**: Run offline test suite and CLI smoke test (Codex verifies).

## Revision & Proof Status (Codex Verifies)
- **Live CLI verification (Codex):** Editable `.venv` install with `youtube-transcript-api 1.2.6` verified on `https://www.youtube.com/watch?v=aircAruvnKk` and `https://www.youtube.com/watch?v=IHZwWFHWa-w` together: 2 succeeded, 0 failed, 3 Markdown outputs, timestamp links to both IDs in synthesis (`1.0.3` gave empty XML for one attempted video).
- **Latest narrow correction (file tools only, offline rerun pending Codex):**
  - `src/youtube_to_md/formatter.py`: Updated `_extract_knowledge_sections` to draw from a larger candidate keyword pool (`max(max_topics * 6, 24)`) so frequency ties do not fill all topic slots from an intro segment, ensuring timeline spread without dumping all captions.
  - `pyproject.toml`: Raised minimum dependency to `youtube-transcript-api>=1.2.6`.
  - `baslaticilar/run-offline-tests.cmd`: Preserved `unittest` exit code across `pause` via `TEST_EXIT`.
  - `README.md`: Updated with live CLI verification results and offline rerun pending Codex.
- **Exact test commands for Codex verification:**
  - `set PYTHONPATH=src && py -3 -m unittest discover -s tests -p "test_*.py" -v`
  - `set PYTHONPATH=src && py -3 -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo`

## Future Roadmap (Visual & Playlist)
- [ ] **T-101**: Playlist URL expansion via `yt-dlp --flat-playlist`.
- [ ] **T-102**: Gemini multimodal fallback & `visual-code` mode (check official `google-genai` docs before implementing).
- [ ] **T-103**: Map-Reduce synthesis for 10+ videos.
