@echo off
cd /d "%~dp0"
echo Starting AgriSense ML (http://localhost:8501)...
".\.venv\Scripts\streamlit.exe" run app.py
