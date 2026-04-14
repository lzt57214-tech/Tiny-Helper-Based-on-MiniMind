@echo off
setlocal
cd /d "%~dp0"

set "BASE=checkpoints\stage1_pretrain\checkpoint-latest.pt"
set "DATA=dataset\processed\lora_stage1_action.jsonl"

if not exist "%BASE%" (
	echo [error] base checkpoint not found: %BASE%
	echo Please make sure stage1 base is ready.
	exit /b 1
)

if not exist "%DATA%" (
	echo [info] dataset not found: %DATA%
	echo [info] generating dataset first...
	python scripts\data_prep.py --tts-count 2000 --chat-count 2000 --chat-action chat --shuffle --output "%DATA%"
	if errorlevel 1 exit /b 1
)

python scripts\train_stage1_lora.py --base-checkpoint "%BASE%" --data "%DATA%" --max-rows 4000 --epochs 3 --batch-size 16 --seq-len 256 --checkpoint-dir checkpoints\stage1_lora_action --log-csv logs\train_stage1_lora_action.csv
