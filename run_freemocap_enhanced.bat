@echo off
rem FreeMoCap with the multi-actor panel. Uses the Python of the active environment (or set FREEMOCAP_PYTHON).
if "%FREEMOCAP_PYTHON%"=="" set FREEMOCAP_PYTHON=python
"%FREEMOCAP_PYTHON%" "%~dp0run_freemocap_enhanced.py" %*
if errorlevel 1 pause
