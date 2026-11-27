@echo off
setlocal
cd /d "%~dp0"
python -B "%~dp0open_lab.py"
if errorlevel 1 pause
