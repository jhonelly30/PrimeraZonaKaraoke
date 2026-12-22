@echo off
cd /d "%~dp0"
echo Iniciando PrimeraZonaKaraoke en http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
"%~dp0.venv\Scripts\python.exe" app.py
pause
