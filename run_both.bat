@echo off
cd /d "%~dp0"
if exist "venv\Scripts\activate" call venv\Scripts\activate
start "ProvRAG 8501" cmd /k streamlit run app.py --server.port 8501
start "ProvRAG 8502" cmd /k streamlit run app.py --server.port 8502
