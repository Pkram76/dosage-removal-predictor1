@echo off
REM Double-click to start the Adsorption Dosage-Removal Predictor app.
cd /d "%~dp0"
REM Laptop-only settings: OneDrive folders do not send normal file-change signals,
REM so Streamlit checks files by polling and reloads when code changes.
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=poll
set STREAMLIT_SERVER_RUN_ON_SAVE=true
"C:\Users\psudh\AppData\Local\Programs\Python\Python311\python.exe" -m streamlit run app.py
pause
