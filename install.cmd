@echo off
where py >nul 2>nul
if errorlevel 1 (
    python "%~dp0install.py" %*
) else (
    py -3 "%~dp0install.py" %*
)
exit /b %errorlevel%
