@echo off
rem One-time setup + gate 0. Uses Python 3.12 (else 3.13/3.14) in a local .venv (the default Python 3.15 has no torch wheels).
rem Run from anywhere:  C:\PhD\code\grokking-h1\scripts\setup_windows.bat
cd /d "%~dp0\.."
if not exist logs mkdir logs
set LOG=logs\setup_smoke.txt
echo === setup %DATE% %TIME% === > %LOG%
nvidia-smi >> %LOG% 2>&1
if exist .venv\Scripts\python.exe goto venvok
for %%V in (3.12 3.13 3.14) do (
  echo trying python %%V >> %LOG%
  py -%%V -m venv .venv >> %LOG% 2>&1
  if exist .venv\Scripts\python.exe goto venvok
)
echo FAILED: no usable Python 3.12/3.13/3.14 >> %LOG%
goto fail
:venvok
call .venv\Scripts\activate.bat
python --version >> %LOG% 2>&1
python -m pip install -q --upgrade pip >> %LOG% 2>&1
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if not errorlevel 1 goto havetorch
for %%C in (cu126 cu124 cu121) do (
  echo trying torch %%C >> %LOG%
  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/%%C >> %LOG% 2>&1
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
  if not errorlevel 1 goto havetorch
)
echo FAILED: no CUDA-enabled torch could be installed >> %LOG%
goto fail
:havetorch
pip install -q -r requirements.txt >> %LOG% 2>&1
python scripts\smoke.py >> %LOG% 2>&1
echo exit code %ERRORLEVEL% >> %LOG%
type %LOG%
echo.
echo Log saved to %CD%\%LOG%
goto end
:fail
type %LOG%
echo.
echo SETUP FAILED - tell Claude; the log is %CD%\%LOG%
:end
pause
