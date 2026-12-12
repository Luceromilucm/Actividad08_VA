@echo off
REM Demo interactiva de la pregunta 3 (todo queda dentro de esta carpeta)
cd /d "%~dp0"
set DEEPFACE_HOME=%~dp0
set PYTHONUTF8=1
set TF_CPP_MIN_LOG_LEVEL=3
".venv\Scripts\streamlit.exe" run p3_demo_interfaz.py
pause
