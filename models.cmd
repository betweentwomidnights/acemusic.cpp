@echo off
setlocal
cd /d "%~dp0"
if exist "bin\acemusic-download-models.exe" goto packaged
if exist "native\target\release\acemusic-download-models.exe" goto native
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" tools\download_models.py %*
exit /b %errorlevel%

:packaged
"bin\acemusic-download-models.exe" %*
exit /b %errorlevel%

:native
"native\target\release\acemusic-download-models.exe" %*
exit /b %errorlevel%
