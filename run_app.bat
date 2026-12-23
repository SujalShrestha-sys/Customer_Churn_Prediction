@echo off
rem Double-click this file to start the app.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time. This can take a few minutes...
    python -m venv .venv
)

".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
".venv\Scripts\python.exe" -m streamlit run app.py
pause
