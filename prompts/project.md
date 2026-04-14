# Tiny-Helper 项目完整方案

## 1. 项目目标
- 支持中文基础语言理解与生成
- 支持指令/对话能力
- 支持意图识别与分类
- 支持结构化 TTS JSON 输出，并自动调用 Windows 本地 TTS 服务朗读
- 支持 Docker 打包环境，远端 GPU 服务器高效训练

---

## 2. 数据集体系与目录结构

```
tiny-helper/
  dataset/
    raw/
      minimind/         # minimind 迁移原始数据
      belle/            # BELLE原始数据
      clue/             # CLUE原始数据
      smp2017/          # SMP2017原始数据
    processed/
      pretrain.jsonl            # 预训练/基础SFT合并清洗后
      sft.jsonl                 # SFT微调合并清洗后
      dpo.jsonl                 # RLHF/DPO合并清洗后
      lora.jsonl                # LoRA微调合并清洗后
      intent.jsonl              # 意图识别/分类合并清洗后
      tts_structured.jsonl      # TTS JSON生成专用样本
    scripts/
      ...                # 数据清洗、格式转换、推理集成脚本
    README.md
```

- raw/：存放所有原始数据，便于溯源
- processed/：所有训练/微调/推理用数据，统一为 .jsonl 格式，字段如 input/output
- scripts/：数据处理、推理、TTS集成等脚本

---

## 3. 数据集状态说明

### 3.1 已有（原项目迁移）
- pretrain_hq.jsonl、sft_512.jsonl、sft_1024.jsonl、sft_2048.jsonl、sft_mini_512.jsonl
- dpo.jsonl、r1_mix_1024.jsonl、rlaif-mini.jsonl
- lora_identity.jsonl、lora_medical.jsonl

### 3.2 新增（需清洗/统一格式）
- BELLE_train_1M_CN/train_1M_CN.jsonl（指令/对话）
- CLUE/news2016zh_corpus/*.txt、webText2019zh_corpus/*.txt、wiki2019zh_corpus/*.txt（大规模中文文本）
- SMP2017_LREC/ReleasedData/Task1data、Task2data（意图识别/分类）

### 3.3 TTS JSON生成专用
- processed/tts_structured.jsonl（需人工/半自动标注，或用大模型生成）

---

## 4. 数据清洗与格式统一
- 编写脚本将 BELLE、CLUE、SMP2017 等原始数据统一转换为 processed/ 下标准 .jsonl 格式
- TTS JSON样本建议单独整理，input为自然语言指令，output为结构化JSON字符串
- 保留 minimind 迁移数据原样，后续如需统一格式可一并处理

---

## 5. 训练与微调流程
- 预训练：processed/pretrain.jsonl（CLUE、BELLE、pretrain_hq 等合并清洗后）
- SFT：processed/sft.jsonl（SFT相关、BELLE、结构化输出样本合并）
- RLHF/DPO/LoRA：processed/dpo.jsonl、lora.jsonl
- 意图识别/结构化输出：processed/intent.jsonl、tts_structured.jsonl

---

## 6. 训练过程记录与稳定性机制

### 6.1 训练过程记录
- 自动记录每轮（epoch）和每N步（如100步）关键指标：
  - 训练损失（loss）、验证损失、准确率（如适用）、学习率、训练用时、显存占用等
- 记录表格建议：
  | Epoch | Step | Train Loss | Val Loss | Accuracy | LR | Time | GPU Mem |
  |-------|------|------------|----------|----------|----|------|---------|
- 每轮保存一份日志（如 train_log.csv），便于后续报告撰写和可视化

### 6.2 检查点与稳定性
- 每1个epoch或每1000步保存一次检查点（checkpoint），文件如 checkpoint-epoch1/、checkpoint-step1000/
- 检查点内容包括：模型权重、优化器状态、训练进度等
- 训练脚本支持 resume_from_checkpoint，断点续训
- 检查点间隔可根据数据量和显存适当调整，建议不低于1个epoch或1000步，避免频繁IO
- 训练异常自动重试，日志中记录异常与修复过程

---

## 7. TTS JSON生成任务与提示词方案

### 6.1 任务目标
- 输入：自然语言指令
- 输出：结构化 TTS JSON

### 6.2 成熟稳定的提示词（Prompt）

你是一个专业的语音合成（TTS）指令解析助手。请将用户的自然语言指令准确转换为结构化 JSON，严格遵循如下格式：

{
  "action": "tts",
  "text": "...",           // 需要朗读的内容
  "voice": "...",          // 朗读人声类型，如 female/male/child，未指定时默认 female
  "rate": "...",           // 语速，可选 fast/normal/slow，未指定时默认 normal
  "volume": "...",         // 音量，可选 loud/normal/soft，未指定时默认 normal
  "language": "zh-CN"      // 语言，始终为 zh-CN
}

- 只输出有效 JSON，不要输出任何解释、注释或多余内容。
- 用户指令中未明确指定的参数请使用合理默认值。
- 若指令中包含多条需朗读的内容，请仅输出一条 JSON，text 字段合并所有内容。
- 若指令无效或与TTS无关，输出 {"action": "none"}。
- 保证输出严格为单行JSON，字段顺序与上述一致。

用户指令：{input}

---

## 7. 推理与TTS集成流程
1. 用户输入自然语言指令
2. 用上述 prompt+input 送入大模型，获得结构化 JSON
3. 解析 JSON，调用本地 TTS 服务朗读（如 pyttsx3、edge-tts、SAPI 等）
4. 支持批量/交互式推理

---

## 8. 远端训练与Docker环境方案

### 8.1 Docker 镜像与环境准备
- 构建包含所有依赖的 Docker 镜像（如 Python、PyTorch、transformers、pyttsx3、数据处理脚本等）
- Dockerfile 示例需包含 requirements.txt、数据集挂载、模型代码等
- 推荐将 tiny-helper 目录整体作为 build context，便于统一管理

### 8.2 数据集打包与挂载
- processed/ 下所有训练/微调用数据集建议单独打包（如 .tar.gz/.zip），避免大文件频繁复制
- Docker 容器运行时通过 -v 参数挂载本地数据集目录到容器内（如 /workspace/dataset/processed）
- 若数据集过大，建议在远端服务器预先上传并解压，或使用对象存储（如OSS、S3）拉取

### 8.3 远端环境配置注意事项
- 远端服务器需具备 GPU（如 A100、V100、3090 等），并正确安装 CUDA、cuDNN
- 建议使用 nvidia-docker2 或 --gpus all 参数，确保容器内可见 GPU
- 远端需开放 SSH/SCP/rsync 端口，便于代码和数据同步
- 训练日志、模型权重建议输出到挂载目录，便于本地拉取和断点续训

### 8.4 Dockerfile 关键配置
- 明确指定 Python 版本、CUDA 基础镜像
- requirements.txt 中列全所有依赖（如 transformers、datasets、pyttsx3、torch、tqdm 等）
- ENTRYPOINT/CMD 支持传参，便于远端灵活指定训练脚本和参数
- 示例挂载命令：
  docker run --gpus all -v /your/local/dataset:/workspace/dataset -v /your/local/output:/workspace/output your-image:tag python train.py --data_dir /workspace/dataset/processed --output_dir /workspace/output

### 8.5 远端训练注意事项
- 确认数据集路径、模型保存路径均为挂载目录，避免容器销毁后数据丢失
- 训练前可用 nvidia-smi 检查 GPU 状态
- 建议训练脚本支持断点续训（如 transformers Trainer 的 resume_from_checkpoint）
- 训练日志建议实时输出到文件，便于远程 tail -f 监控
- 训练完成后及时将模型权重、日志、结果文件同步回本地

### 8.6 远端安全与合规
- 不要在 Docker 镜像中硬编码敏感信息（如密钥、token）
- 镜像构建完成后可推送到私有 registry，远端拉取
- 训练数据如涉及隐私，注意加密传输和访问权限

---

## 9. 推荐下一步
1. 按建议调整数据集目录结构，迁移原始数据到 raw/，清洗后存 processed/
2. 编写数据清洗/格式统一脚本
3. 编写推理与本地 TTS 集成脚本（如 infer_and_tts.py）
4. 编写 Dockerfile 和 requirements.txt，打包环境
5. 远端服务器部署、挂载数据集，启动训练
6. 设计测试用例，验证端到端流程
7. 持续扩充 tts_structured.jsonl，提升模型结构化输出能力

---

如需具体脚本、Dockerfile、数据清洗代码、TTS调用代码或推理集成示例，请随时告知。
