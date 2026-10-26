@echo off
echo Setting up MedicalRAG environment...

:: Create a Python virtual environment named "venv" if it doesn't exist
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate the virtual environment
call venv\Scripts\activate

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Install dependencies from requirements.txt
echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Setup is complete! You can now run the app using "run.bat".
pause
