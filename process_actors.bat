@echo off
rem Multi-actor processing panel without starting FreeMoCap: pick a recording folder and press Process.
if "%FREEMOCAP_PYTHON%"=="" set FREEMOCAP_PYTHON=python
"%FREEMOCAP_PYTHON%" "%~dp0actor_panel.py" %*
if errorlevel 1 pause
