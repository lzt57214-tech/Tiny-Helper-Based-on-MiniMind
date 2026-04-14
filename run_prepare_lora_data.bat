@echo off
setlocal
cd /d "%~dp0"

python scripts\data_prep.py --tts-count 2000 --chat-count 2000 --chat-action chat --shuffle --output dataset\processed\lora_stage1_action.jsonl
