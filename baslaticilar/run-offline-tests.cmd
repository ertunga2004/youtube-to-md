@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
set "PY_CMD=py -3"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"
%PY_CMD% -m unittest discover -s tests -p "test_*.py" -v
set "TEST_EXIT=%ERRORLEVEL%"
echo.
pause
exit /b %TEST_EXIT%
