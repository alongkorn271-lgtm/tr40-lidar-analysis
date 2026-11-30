@echo off
rem Log the AstroPark all-sky status (Clear / Cloudy) into <env_log_dir>\<Month-YYYY>-logs\skycam_YYYYMMDD.csv
rem (env_log_dir in auto_config.local.json). The camera API only gives the latest image, so this has
rem to run while measuring: no argument = once (Task Scheduler every 5 min), --loop = every 5 min until closed.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
py -3 env_log.py sky %*
