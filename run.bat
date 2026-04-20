@echo off
:: Ensure the script runs in the correct directory even if run as admin
cd /d "%~dp0"

echo Starting AI Tutor System...

:: Check if virtual environment exists, create if not
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate the virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

:: Install updates/dependencies
echo Installing dependencies...
pip install -r requirements.txt

:: Run the Streamlit app
echo Starting Streamlit app...
streamlit run app.py

pause
