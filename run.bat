@echo off
echo Starting the MedicalRAG + ProvRAG dashboard...
cd /d "%~dp0"
if not exist "venv\" (
    echo Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)
call venv\Scripts\activate
streamlit run app.py
pause
