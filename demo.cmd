@echo off
setlocal
cd /d "%~dp0"
python scripts\search_demo.py
if errorlevel 1 (
 echo Install Python 3.10 and PySide6 first: python -m pip install PySide6
 pause
)
