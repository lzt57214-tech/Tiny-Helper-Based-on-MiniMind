# 使用本地可用的Python镜像作为基础镜像
FROM mcr.microsoft.com/devcontainers/python:3-3.10-bookworm

# 设置工作目录
WORKDIR /app

# 复制requirements.txt并安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 暴露端口（根据需要调整）
# EXPOSE 8000  # 用于serve_openai_api.py
# EXPOSE 8501  # 用于web_demo.py

# 默认命令：保持容器持续运行
CMD ["tail", "-f", "/dev/null"]