@echo off
cd /d "%~dp0"
py -3.9 noise_reducer.py %*
