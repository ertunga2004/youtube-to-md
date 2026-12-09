# Baslaticilar (Windows Launchers)

Double-click any `.cmd` file below to run `youtube-to-md` without typing terminal commands.
Each launcher prefers `.venv\Scripts\python.exe` when a project-local virtual environment exists, and falls back to `py -3`.

- `run-offline-tests.cmd`: Runs `python -m unittest discover -s tests -p "test_*.py" -v` using local fixtures.
- `demo-fixture-run.cmd`: Runs `yt2md` against `tests/fixtures/sample_urls.txt` and writes Markdown notes to `output-demo/`.
- `convert-url.cmd`: Invokes `python -m youtube_to_md.cli --prompt-url --out-dir output` so Python reads the URL directly from stdin (avoiding batch `&` interpolation issues) and writes notes to `output/`.
- `convert-visual-code.cmd`: Invokes `python -m youtube_to_md.cli --prompt-url --mode visual-code --extract-frames --skip-sponsors --out-dir output` to extract `.png` keyframes (`ffmpeg`), skip SponsorBlock sponsor segments, and run multimodal visual/code analysis (defaults to OpenCode NVIDIA NIM, or `--llm-provider gemini` via CLI).
