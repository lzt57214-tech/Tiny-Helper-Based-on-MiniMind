@echo off
setlocal
cd /d "%~dp0"

REM Stage1 base + single LoRA adapter runtime.
set "CKPT=checkpoints\stage1_pretrain\checkpoint-latest.pt"
set "LORA=checkpoints\stage1_lora_action\lora-adapter-latest.pt"

if not exist "%CKPT%" (
	echo [error] checkpoint not found: %CKPT%
	echo Please prepare stage1 base first.
	exit /b 1
)

if exist "%LORA%" (
	echo [info] using lora adapter: %LORA%
	python scripts\chat_tts.py --interactive --show-json --speak --default-action chat --checkpoint "%CKPT%" --lora-adapter "%LORA%" --max-new-tokens 128 --temperature 0.4
) else (
	echo [warn] lora adapter not found, fallback to base-only mode.
	python scripts\chat_tts.py --interactive --show-json --speak --default-action chat --checkpoint "%CKPT%" --max-new-tokens 128 --temperature 0.4
)
