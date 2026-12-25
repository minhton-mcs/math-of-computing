@echo off
setlocal
set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=%USERPROFILE%\Documents\GitHub\math-of-computing"
if not exist "%TARGET%\pyproject.toml" (
  echo Repository folder not found at: %TARGET%
  echo Open GitHub Desktop - Show in Explorer, copy the folder path.
  set /p "TARGET=Paste the math-of-computing folder path here: "
)
if not exist "%TARGET%\pyproject.toml" (
  echo ERROR: invalid repository folder.
  pause
  exit /b 1
)
py -3 "%~dp0apply_loc_report.py" "%TARGET%"
if errorlevel 1 (
  echo Trying python instead of py...
  python "%~dp0apply_loc_report.py" "%TARGET%"
)
if errorlevel 1 (
  echo Integration failed. Please send the error message to ChatGPT.
  pause
  exit /b 1
)
echo.
echo DONE. Return to GitHub Desktop and inspect the 6 changed files.
echo Do not commit generated backups - they are stored beside this script, not in the repository.
pause
