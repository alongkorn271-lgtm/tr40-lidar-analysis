@echo off
rem The auto-run window: pick the days, run, watch the progress (docs\auto_run_guide.md).
cd /d "%~dp0"
start "" pyw -3 auto_run_gui.py
