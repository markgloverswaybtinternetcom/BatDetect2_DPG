title Random Crickets, Small MammalsTraining Console
set "MODEL=%~dp0CricketsSmallMammalsTraining\Models"

REM If first argument (%1) exists, override default
if not "%~1"=="" (
    set "MODEL=%~1"
)

:loop
	uv run "%~dp0train_model.py" "%~dp0CricketsSmallMammalsTraining\TrainingData" "%~dp0CricketsSmallMammalsTraining\ValidationData"  "%MODEL%"
goto loop
pause