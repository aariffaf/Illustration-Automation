@echo off
rem Starts the Vector Tracer app and opens it in the browser.
cd /d "%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0app.py"
