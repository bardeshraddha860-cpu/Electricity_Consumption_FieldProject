@echo off
cd /d "%~dp0"
echo Starting Electricity Analytics from: %cd%
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate
pip install -r requirements.txt
python app.py
pause
