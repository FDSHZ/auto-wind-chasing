@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "runner=%ZHUIFENG_PYTHON%"
if defined runner if exist "%runner%" goto run
set "runner=%VIRTUAL_ENV%\Scripts\python.exe"
if defined VIRTUAL_ENV if exist "%runner%" goto run
set "runner=%CONDA_PREFIX%\python.exe"
if defined CONDA_PREFIX if exist "%runner%" goto run
set "runner=%~dp0.venv\Scripts\python.exe"
if exist "%runner%" goto run
py -3 -V >nul 2>nul
if not errorlevel 1 goto py
for %%P in (python3.exe python.exe) do (
    if not "%%~$PATH:P"=="" (
        "%%~$PATH:P" -V >nul 2>nul
        if not errorlevel 1 (
            set "runner=%%~$PATH:P"
            goto run
        )
    )
)
echo 找不到 Python。请安装 Python 3 或设置 ZHUIFENG_PYTHON。
pause
exit /b 1

:py
py -3 "%~dp0zhuifeng.py" %*
exit /b %errorlevel%

:run
"%runner%" "%~dp0zhuifeng.py" %*
exit /b %errorlevel%
