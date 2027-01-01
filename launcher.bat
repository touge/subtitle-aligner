@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

title subtitle-aligner
cd /d "%~dp0"

rem -----------------------------------------------------------------
rem subtitle-aligner Windows Launcher
rem
rem Usage:
rem   launcher.bat                       -> read host/port from config.yaml
rem   launcher.bat 7015                  -> shortcut for port 7015
rem   launcher.bat --port 7015           -> specify port
rem   launcher.bat --host 127.0.0.1      -> specify host (--listen / -ip)
rem   launcher.bat --no-pause            -> never pause on exit
rem -----------------------------------------------------------------
set "HOST="
set "PORT="
set "NO_PAUSE=false"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto detect_env

set "ARG=%~1"
if not "!ARG:~0,1!"=="-" (
    set "PORT=%~1"
    shift
    goto parse_args
)
if /i "%~1"=="--port" ( set "PORT=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="-port"  ( set "PORT=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="-p"     ( set "PORT=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--host" ( set "HOST=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="-host"  ( set "HOST=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="-ip"    ( set "HOST=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--no-pause" ( set "NO_PAUSE=true" & shift & goto parse_args )

set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto parse_args

:detect_env
echo ==========================================================
echo   subtitle-aligner Startup Script
echo ==========================================================
echo [INFO] Working directory: %CD%

set "PYTHON_EXE="
if exist "%~dp0python3.11\python.exe" (
    set "PYTHON_EXE=%~dp0python3.11\python.exe"
    set "PATH=%~dp0python3.11;%~dp0python3.11\Scripts;%~dp0python3.11\Library\bin;!PATH!"
    echo [INFO] Found local env: %~dp0python3.11
    goto python_found
)
for /d %%D in ("%~dp0python3.*") do (
    if exist "%%D\python.exe" (
        set "PYTHON_EXE=%%D\python.exe"
        set "PATH=%%D;%%D\Scripts;%%D\Library\bin;!PATH!"
        echo [INFO] Found local env: %%D
        goto python_found
    )
)
where python >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "PYTHON_EXE=python"
    echo [INFO] Using system python
    goto python_found
)

echo [ERROR] No usable Python environment found!
set "EXIT_CODE=1"
goto final_exit

:python_found
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"

set "SERVE_ARGS="
if not "!HOST!"=="" set "SERVE_ARGS=!SERVE_ARGS! --host !HOST!"
if not "!PORT!"=="" set "SERVE_ARGS=!SERVE_ARGS! --port !PORT!"

echo [Launcher] Starting subtitle-aligner ^(default host/port from config.yaml^)...
echo [Command] "!PYTHON_EXE!" -m subtitle_aligner.cli serve!SERVE_ARGS!!EXTRA_ARGS!
echo.

"!PYTHON_EXE!" -m subtitle_aligner.cli serve!SERVE_ARGS!!EXTRA_ARGS!
set "EXIT_CODE=%ERRORLEVEL%"

:final_exit
echo.
echo ==========================================================
echo   subtitle-aligner stopped (Exit Code: %EXIT_CODE%)
echo ==========================================================
if "%NO_PAUSE%"=="false" (
    if %EXIT_CODE% neq 0 pause
)
endlocal
exit /b %EXIT_CODE%
