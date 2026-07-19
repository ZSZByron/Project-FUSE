# ============================================================
# FUSE Dockerfile — 单容器一键部署
# ------------------------------------------------------------
# 包含：FastAPI + User UI + Admin UI + BERT 微调权重 (model_7.3)
# 暴露：8000 (API) / 7860 (User UI) / 7861 (Admin UI)
# 依赖：外部 .env 提供 ZHIPU_API_KEY / DEEPSEEK_API_KEY
# ============================================================

FROM python:3.10-slim

# ---------- 1. 系统依赖 ----------
# libgomp1: PyTorch CPU 所需
# curl:     healthcheck 用
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ---------- 2. 工作目录 ----------
WORKDIR /app/FUSE

# ---------- 3. 先装依赖（利用 Docker 缓存层）----------
#   只 COPY requirements，源码变更不会触发重新 pip install
COPY FUSE/requirements.txt /app/FUSE/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ---------- 4. COPY 源码 ----------
#   .dockerignore 已排除 __pycache__/tests/scripts/data
COPY FUSE/src/        /app/FUSE/src/
COPY FUSE/start_demo.ps1 /app/FUSE/

# ---------- 5. COPY 模型权重（最大层，~400MB）----------
COPY FUSE/models/model_7.3/model.safetensors /app/FUSE/models/model_7.3/model.safetensors
COPY FUSE/models/model_7.3/trainer_state.pt  /app/FUSE/models/model_7.3/trainer_state.pt

# ---------- 6. COPY 入口脚本 ----------
COPY FUSE/entrypoint.sh /app/FUSE/entrypoint.sh
RUN chmod +x /app/FUSE/entrypoint.sh

# ---------- 7. 环境变量默认值 ----------
ENV SERVER_NAME=0.0.0.0 \
    API_PORT=8000 \
    USER_UI_PORT=7860 \
    ADMIN_UI_PORT=7861 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# ---------- 8. 暴露端口 ----------
EXPOSE 8000 7860 7861

# ---------- 9. Healthcheck ----------
#   API 的 /health 不需要鉴权，最适合做存活探针
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fs http://127.0.0.1:8000/health || exit 1

# ---------- 10. 启动 ----------
CMD ["/app/FUSE/entrypoint.sh"]
