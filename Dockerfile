# ============================================================
# FUSE Dockerfile — Demo 分支（轻量版，不含模型权重）
# ------------------------------------------------------------
# 基于 Mock 模式：关键词概率模拟，无需 BERT 权重
# 镜像体积 ~1GB（python:3.10-slim + torch CPU + gradio + fastapi）
# 暴露：8000 (API) / 7860 (User UI) / 7861 (Admin UI)
#
# 如需真实模型推理，请切到 v7.5 分支并使用其 Dockerfile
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
COPY FUSE/requirements.txt /app/FUSE/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ---------- 4. COPY 源码 ----------
#   只 COPY 演示运行所需的源码和配置
COPY FUSE/src/ /app/FUSE/src/

# ---------- 5. COPY 入口脚本 ----------
COPY FUSE/entrypoint.sh /app/FUSE/entrypoint.sh
RUN chmod +x /app/FUSE/entrypoint.sh

# ---------- 6. 环境变量默认值 ----------
ENV SERVER_NAME=0.0.0.0 \
    API_PORT=8000 \
    USER_UI_PORT=7860 \
    ADMIN_UI_PORT=7861 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# ---------- 7. 暴露端口 ----------
EXPOSE 8000 7860 7861

# ---------- 8. Healthcheck ----------
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -fs http://127.0.0.1:8000/health || exit 1

# ---------- 9. 启动 ----------
CMD ["/app/FUSE/entrypoint.sh"]
