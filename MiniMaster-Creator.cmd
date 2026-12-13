@echo off
setlocal
cd /d "%~dp0"
python -m minimaster creator %*
if errorlevel 1 pause
