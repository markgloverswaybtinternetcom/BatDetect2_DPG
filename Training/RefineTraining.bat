title Refine Training Console
set "MODEL=%~dp0BatTraining\Models\model_263_E702.pth.tar"

REM If first argument (%1) exists, override default
if not "%~1"=="" (
    set "MODEL=%~1"
)

:loop
	uv run "%~dp0train_model.py" "%~dp0BatTraining\TrainingData" "%~dp0BatTraining\ValidationData"  "%MODEL%" --lr 0.00005 --patience 80
goto loop
pause