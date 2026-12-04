@echo off
REM MCS2 stage + HydraHarp 400 photon-counting step-scan acquisition
cd /d "%~dp0"
".venv\Scripts\python.exe" main_counter.py %*
pause
