# tiny-helper (Stage1 + Direct LoRA)

## 项目状态（2026-03-30）

当前仓库已收敛为一条最小可执行链路：

1. 数据准备（统一 action/text JSON 输出）
2. Stage1 基座直连 LoRA 训练
3. 交互推理（可选本地 TTS）
4. 自动化评估（聊天质量 + 双意图识别）

与早期版本相比，当前实现强调单文件入口：

- 数据准备使用单入口脚本
- 训练入口在单文件内完成参数组织与进程内调用（不再用 subprocess 跳转）
- 评估入口直接调用推理 runner（不再通过 chat_tts 二次转发）

## 核心入口文件

- scripts/data_prep.py
	- 作用：构建 LoRA 训练集（默认 2000 tts + 2000 chat）
	- 输出：dataset/processed/lora_stage1_action.jsonl

- scripts/train_stage1_lora.py
	- 作用：Stage1 基座直连 LoRA 训练入口
	- 特点：进程内调用 train_core，保留 legacy checkpoint 兼容模型构建

- scripts/chat_tts.py
	- 作用：交互推理入口，输出归一为 {action,text}
	- 特点：可选 --speak 进行本地语音播报

- scripts/auto_model_eval.py
	- 作用：自动化评估入口
	- 聊天评估：20 条综合样本，多维评分并输出各项平均分
	- 意图评估：默认 50 条（chat/tts 各半）并计算准确率

## 关键依赖关系（只保留必要链路）

- 训练链路
	- scripts/train_stage1_lora.py -> scripts/train_core.py
	- scripts/train_stage1_lora.py -> scripts/train_legacy.py（仅导入 legacy 模型构建函数）

- 推理链路
	- scripts/chat_tts.py -> scripts/infer_strict.py
	- scripts/infer_strict.py -> scripts/tiny_char_lm.py

- 评估链路
	- scripts/auto_model_eval.py -> scripts/infer_strict.py（直接调用）

- TTS 工具
	- scripts/chat_tts.py / scripts/infer_strict.py 共用 scripts/infer_and_tts.py 中的兼容与播报工具

## 快速开始

### 0) 安装依赖

```bash
pip install -r requirements.txt
```

### 1) 准备 LoRA 数据（4000 条）

```bash
python scripts/data_prep.py --tts-count 2000 --chat-count 2000 --chat-action chat --shuffle --output dataset/processed/lora_stage1_action.jsonl
```

Windows 一键脚本：

```bat
run_prepare_lora_data.bat
```

输出样本中 output 字段格式：

```json
{"action":"tts","text":"..."}
```

```json
{"action":"chat","text":"..."}
```

### 2) 训练 LoRA

```bash
python scripts/train_stage1_lora.py --base-checkpoint checkpoints/stage1_pretrain/checkpoint-latest.pt --data dataset/processed/lora_stage1_action.jsonl --max-rows 4000 --epochs 3 --batch-size 16 --seq-len 256 --checkpoint-dir checkpoints/stage1_lora_action --log-csv logs/train_stage1_lora_action.csv
```

Windows 一键脚本：

```bat
run_train_stage1_lora.bat
```

### 3) 交互推理

```bat
run_chat_tts.bat
```

等价命令：

```bash
python scripts/chat_tts.py --interactive --show-json --speak --default-action chat --checkpoint checkpoints/stage1_pretrain/checkpoint-latest.pt --lora-adapter checkpoints/stage1_lora_action/lora-adapter-latest.pt --max-new-tokens 128 --temperature 0.4
```

### 4) 自动化评估

```bash
python scripts/auto_model_eval.py --checkpoint checkpoints/stage1_pretrain/checkpoint-latest.pt --lora-adapter checkpoints/stage1_lora_action/lora-adapter-latest.pt --intent-cases 50 --output logs/auto_model_eval_report.json
```

评估会输出：

- chat_eval.summary
	- case_count
	- avg_total
	- pass_rate_ge_0_6
	- avg_scores（relevance/completeness/fluency/format_clean/intent_ok/total）
- intent_eval.summary
	- total_cases
	- accuracy
	- recall_chat
	- recall_tts

## 关键产物

- dataset/processed/lora_stage1_action.jsonl
- dataset/processed/lora_stage1_action.summary.json
- checkpoints/stage1_lora_action/lora-adapter-latest.pt
- logs/train_stage1_lora_action.csv
- logs/auto_model_eval_report.json

## 备注

- 若环境缺少 torch，训练/推理会报错，请先安装与本机 CUDA/CPU 匹配的 torch。
- run_docker_linux.sh 提供容器化运行入口，默认挂载 dataset/checkpoints/logs 三个目录。
