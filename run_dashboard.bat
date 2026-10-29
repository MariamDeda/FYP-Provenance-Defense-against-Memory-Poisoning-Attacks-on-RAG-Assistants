@echo off
cd /d "%~dp0"
if exist "venv\Scripts\activate" call venv\Scripts\activate
set PORT=%1
if "%PORT%"=="" set PORT=8501
streamlit run app.py --server.port %PORT%
