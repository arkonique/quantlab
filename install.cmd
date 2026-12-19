@echo off
setlocal
set "QL_ROOT=%LOCALAPPDATA%\QuantLab1"
set "QL_PY=%QL_ROOT%\venv\Scripts\python.exe"
if not exist "%QL_ROOT%\venv" if "%~2"=="" (
    if /i "%~1"=="--remove" goto missing
    if /i "%~1"=="--update" goto missing
)
if exist "%QL_PY%" (
    "%QL_PY%" -I -B -c "import pip, sys; assert sys.version_info >= (3,11)" >nul 2>nul
    if not errorlevel 1 goto install
)
set "QL_PY=%QL_ROOT%\runtime\3.13.18\python\python.exe"
if exist "%QL_PY%" goto install
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime.ps1"
if errorlevel 1 exit /b 1
:install
"%QL_PY%" -I -B "%~dp0install.py" %*
if not "%errorlevel%"=="42" exit /b %errorlevel%
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime.ps1" -FinalizeRemoval
exit /b %errorlevel%
:missing
echo No managed QuantLab installation in "%QL_ROOT%" 1>&2
exit /b 1
