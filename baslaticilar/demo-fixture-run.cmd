@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
set "PY_CMD=py -3"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"
%PY_CMD% -m youtube_to_md.cli --url-file tests\fixtures\sample_urls.txt --fixture-dir tests\fixtures --out-dir output-demo
echo.
echo Output written to: %CD%\output-demo
pause
