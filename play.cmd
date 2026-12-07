@echo off
rem Go2 MuJoCo local play. Args: --env flat^|rough^|stairs^|slope
rem Keys work after you click the MuJoCo window (focus is required).
setlocal
set "PYTHONIOENCODING=utf-8"
set "PY=C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe"
"%PY%" -X utf8 "%~dp0src\play_go2.py" %*
