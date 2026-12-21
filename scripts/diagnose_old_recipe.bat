@echo off
rem Quick check (about 5 min): does the old script's recipe (non-causal attention, beta2=0.999) grok H=1 and H=8?
rem Runs only the E0 "old_recipe" arm (10 runs), then prints the E0 report. Output also saved to logs\diagnose_old_recipe.txt
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
if not exist logs mkdir logs
set LOG=logs\diagnose_old_recipe.txt
echo === %DATE% %TIME% === > %LOG%
python -m grokkit.run go E0 --where "arm=H1|old_recipe,H8|old_recipe" --workers 4 >> %LOG% 2>&1
python -m analysis.report e0 >> %LOG% 2>&1
type %LOG%
echo.
echo Saved to %CD%\%LOG%
pause
