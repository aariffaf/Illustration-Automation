@echo off
rem Opens the New-method paste test page (starts the test server if it is not running yet).
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:47620/ping -TimeoutSec 2) | Out-Null; Start-Process http://127.0.0.1:47620 } catch { Start-Process 'C:\Aariff\Vector_Tracer\.venv\Scripts\pythonw.exe' -ArgumentList '\"C:\Aariff\Vector_Tracer\dev\grad\paste_test\server.py\"' -WorkingDirectory 'C:\Aariff\Vector_Tracer' }"
