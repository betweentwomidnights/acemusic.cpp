@echo off
setlocal enabledelayedexpansion
rem Download the pinned ACE Music V1 Flash GGUFs with curl.exe and verify their SHA-256, without Python.
rem Usage: models.cmd [--stage lm^|dit^|decoder]... [--namespace HF_USER] [--out DIR] [--replace] [--dry-run]

set "REVISION=65bc2dedd29d98cb30d7158778360ad40d2d3f55"
set "MANIFEST_SHA256=e4b839b71cd8f5b78bfc80f80f0e3bf682be0b9809c52ded3c5de2c96c4c1678"
set "NAMESPACE=thepatch"
set "OUT=models"
set "STAGES="
set "REPLACE=0"
set "DRY_RUN=0"

:parse
if "%~1"=="" goto parsed
if /I "%~1"=="--stage" (
  if /I "%~2"=="lm" ( set "STAGES=!STAGES! lm" & shift & shift & goto parse )
  if /I "%~2"=="dit" ( set "STAGES=!STAGES! dit" & shift & shift & goto parse )
  if /I "%~2"=="decoder" ( set "STAGES=!STAGES! decoder" & shift & shift & goto parse )
  echo unknown stage: %~2 ^(lm^|dit^|decoder^) 1>&2 & exit /b 2
)
if /I "%~1"=="--namespace" ( set "NAMESPACE=%~2" & shift & shift & goto parse )
if /I "%~1"=="--out"       ( set "OUT=%~2" & shift & shift & goto parse )
if /I "%~1"=="--replace"   ( set "REPLACE=1" & shift & goto parse )
if /I "%~1"=="--dry-run"   ( set "DRY_RUN=1" & shift & goto parse )
if /I "%~1"=="-h" goto help
if /I "%~1"=="--help" goto help
echo unknown option: %~1 1>&2 & exit /b 1

:parsed
if "%NAMESPACE%"=="" ( echo invalid Hugging Face namespace 1>&2 & exit /b 2 )
echo(%NAMESPACE%| findstr /R /X "[A-Za-z0-9_-]*" >nul || ( echo invalid Hugging Face namespace: %NAMESPACE% 1>&2 & exit /b 2 )
set "REPO=%NAMESPACE%/ACE-Music-V1-Flash-GGUF"
set "URL=https://huggingface.co/%REPO%/resolve/%REVISION%"
set "FILES=LICENSE LICENSE-APACHE-2.0.txt NOTICE"
call :want lm && set "FILES=!FILES! lm-int8.gguf lm-int8/tokenizer.json"
call :want dit && set "FILES=!FILES! dit.gguf dit/tokenizer/tokenizer.json"
call :want decoder && set "FILES=!FILES! decoder.gguf"

echo %REPO%@%REVISION%
echo License: https://huggingface.co/%REPO%/blob/%REVISION%/LICENSE
if "%DRY_RUN%"=="1" (
  for %%F in (%FILES%) do echo [plan] %URL%/%%F -^> %OUT%\%%F
  exit /b 0
)

if not exist "%OUT%" mkdir "%OUT%"
rem The manifest is pinned by hash, and it pins every file.
set "MANIFEST=%OUT%\SHA256SUMS.part"
curl.exe -fsSL --retry 3 -o "%MANIFEST%" "%URL%/SHA256SUMS"
if errorlevel 1 exit /b 1
call :sha256 "%MANIFEST%"
if /I not "!HASH!"=="%MANIFEST_SHA256%" ( del "%MANIFEST%" & echo unexpected checksum manifest 1>&2 & exit /b 1 )

for %%F in (%FILES%) do (
  call :fetch "%%F"
  if errorlevel 1 exit /b 1
)
move /Y "%MANIFEST%" "%OUT%\SHA256SUMS" >nul
echo [done] ACE Music V1 Flash -^> %OUT%\
exit /b 0

:help
echo Usage: models.cmd [--stage lm^|dit^|decoder]... [--namespace HF_USER] [--out DIR] [--replace] [--dry-run]
exit /b 0

:want
if "%STAGES%"=="" exit /b 0
echo %STAGES% | findstr /I /C:" %~1" >nul
exit /b %errorlevel%

:fetch
set "FILE=%~1"
set "DST=%OUT%\%FILE:/=\%"
set "PART=%DST%.part"
set "SUM="
for /f "usebackq tokens=1,2" %%A in ("%MANIFEST%") do if "%%B"=="%FILE%" set "SUM=%%A"
if "%SUM%"=="" ( echo missing checksum for %FILE% 1>&2 & exit /b 1 )
if exist "%DST%" (
  call :sha256 "%DST%"
  if /I "!HASH!"=="%SUM%" ( echo [verified] %FILE% & exit /b 0 )
  if not "%REPLACE%"=="1" ( echo %DST% differs from this release; use --replace or a separate --out 1>&2 & exit /b 1 )
)
for %%D in ("%DST%") do if not exist "%%~dpD" mkdir "%%~dpD"
if exist "%PART%" ( echo [resume] %FILE% ) else ( echo [download] %REPO%/%FILE% )
curl.exe -fL --retry 3 --continue-at - -o "%PART%" "%URL%/%FILE%"
if errorlevel 1 exit /b 1
call :sha256 "%PART%"
if /I not "!HASH!"=="%SUM%" ( del "%PART%" & echo checksum mismatch for %FILE% 1>&2 & exit /b 1 )
move /Y "%PART%" "%DST%" >nul
exit /b 0

:sha256
set "HASH="
for /f "skip=1 delims=" %%H in ('certutil -hashfile "%~1" SHA256') do if not defined HASH set "HASH=%%H"
set "HASH=%HASH: =%"
exit /b 0
