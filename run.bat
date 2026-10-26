@echo off
echo Starting MedicalRAG application...

:: Check if the virtual environment exists
if not exist "venv\" (
    echo Error: Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

:: Activate the virtual environment
call venv\Scripts\activate

:: Run the Streamlit app
echo Launching Streamlit...
streamlit run app.py

pause
