@echo off
rem Unattended daily run for Windows Task Scheduler: fetch new TR40 + Mini-MPL files from the
rem shared folders (auto_config.local.json), then process every day whose inputs changed.
rem Results: <root>\<Month-YYYY>\<day>\out\AUTO-<day>.md; logs: <state_dir>\logs\ (docs\auto_run_guide.md)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
py -3 auto_pipeline.py %*
