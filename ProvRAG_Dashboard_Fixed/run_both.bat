@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\streamlit.exe" (
  start "Medical RAG Assistant - 8501" cmd /k ""%~dp0.venv\Scripts\streamlit.exe" run "%~dp0app.py" --server.port 8501"
  start "ProvRAG Security Dashboard - 8502" cmd /k ""%~dp0.venv\Scripts\streamlit.exe" run "%~dp0dashboard.py" --server.port 8502"
) else (
  echo Activate your Python virtual environment first, then run this file.
  pause
)
