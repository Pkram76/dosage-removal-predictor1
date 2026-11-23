@echo off
REM Double-click to start the Adsorption Dosage-Removal Predictor app.
cd /d "%~dp0"
"C:\Users\psudh\AppData\Local\Programs\Python\Python311\python.exe" -m streamlit run app.py
pause
