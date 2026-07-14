@echo off
cd /d "%~dp0"

echo Activating virtual environment...
call "..\.venv_new\Scripts\activate.bat"

echo Installing required packages (this might take a few minutes the first time)...
pip install Flask Flask-SQLAlchemy opencv-python Pillow tensorflow

echo.
echo Starting Flask server...
python app.py

pause
