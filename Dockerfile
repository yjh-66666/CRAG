# 第一阶段：构建依赖
FROM python:3.11-slim as builder

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制并安装Python依赖
COPY requirements_docker.txt .
RUN pip install --user -r requirements_docker.txt

# 第二阶段：生产镜像
FROM python:3.11-slim

WORKDIR /app

# 从构建阶段复制已安装的Python包
COPY --from=builder /root/.local /root/.local

# 确保脚本在PATH中
ENV PATH="/root/.local/bin:${PATH}"

# 复制应用代码
COPY . .

# 兼容两种构建上下文：
# - 如果 build context 是仓库根目录，则代码会位于 /app/zhi_liao_knowledge_assistant
# - 如果 build context 是 zhi_liao_knowledge_assistant 目录，则代码直接在 /app
# 这里将 /app/zhi_liao_knowledge_assistant 追加到 PYTHONPATH，确保能 import 包。
ENV PYTHONPATH="/app:/app/zhi_liao_knowledge_assistant"

# 创建必要的目录
RUN mkdir -p /app/models /app/chroma_db /app/metadata_db /app/chat_history /app/demo_docs

# 设置环境变量（可以通过docker-compose或运行时覆盖）
ENV PYTHONUNBUFFERED=1 \
    OPENAI_API_KEY="" \
    OPENAI_CHAT_MODEL="deepseek-chat" \
    OPENAI_BASE_URL="https://api.deepseek.com/v1" \
    VECTORSTORE_TYPE="chroma" \
    MILVUS_HOST="milvus" \
    MILVUS_PORT="19530" \
    MILVUS_DB_NAME="default" \
    MILVUS_COLLECTION="rag_documents" \
    EMBEDDING_DEVICE="cpu" \
    AUTH_MODE="jwt" \
    JWT_SECRET="dev_jwt_secret_change_me"

# 暴露FastAPI端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 启动命令：优先使用包路径；若当前构建上下文不包含包目录，则回退到单文件启动
CMD ["sh", "-lc", "python -c \"import importlib; import sys; m=importlib.util.find_spec('zhi_liao_knowledge_assistant.RAG'); print('spec', bool(m));\" >/dev/null 2>&1 && exec uvicorn zhi_liao_knowledge_assistant.RAG:create_app --host 0.0.0.0 --port 8000 || exec uvicorn RAG:create_app --host 0.0.0.0 --port 8000" ]