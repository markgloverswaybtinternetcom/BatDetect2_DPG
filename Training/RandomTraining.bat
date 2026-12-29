title Random Bat Model Training Console
set "MODEL=%~dp0BatTraining\Models"

REM If first argument (%1) exists, override default
if not "%~1"=="" (
    set "MODEL=%~1"
)

:loop
	uv run "%~dp0train_model.py" "%~dp0BatTraining\TrainingData" "%~dp0BatTraining\ValidationData"  "%MODEL%"
goto loop
pause