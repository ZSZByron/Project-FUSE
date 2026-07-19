#!/bin/bash
# ============================================================
# FUSE 容器入口脚本
# 同容器内启动 3 个服务：FastAPI(:8000) + User UI(:7860) + Admin UI(:7861)
# 任一服务退出则整体退出（容器停止）
# ============================================================
set -e

echo "============================================================"
echo "  FUSE 容器启动"
echo "  工作目录: $(pwd)"
echo "  SERVER_NAME=${SERVER_NAME:-0.0.0.0}"
echo "------------------------------------------------------------"
echo "  API    : http://${SERVER_NAME:-0.0.0.0}:${API_PORT:-8000}/health"
echo "  User UI: http://${SERVER_NAME:-0.0.0.0}:${USER_UI_PORT:-7860}"
echo "  Admin  : http://${SERVER_NAME:-0.0.0.0}:${ADMIN_UI_PORT:-7861}"
echo "============================================================"

# 捕获子进程退出 → 触发整体退出（-n: 任一退出即返回其码）
set -o monitor  # 启用 job control，使 wait -n 可用
trap 'kill $(jobs -p) 2>/dev/null; exit 0' EXIT INT TERM

# ---------- 1. FastAPI ----------
echo "[1/3] 启动 FastAPI (uvicorn)..."
python -m uvicorn src.m4.api:app \
    --host "${SERVER_NAME:-0.0.0.0}" \
    --port "${API_PORT:-8000}" \
    --workers 1 &
PID_API=$!
echo "    ✓ API PID=$PID_API"

# 等 API 就绪（最多 60 秒）
echo "[*] 等待 API 就绪..."
for i in $(seq 1 60); do
    if python -c "import socket,sys; sys.exit(0 if socket.socket().connect_ex(('127.0.0.1', ${API_PORT:-8000}))==0 else 1)" 2>/dev/null; then
        echo "    ✓ API 就绪 (${i}s)"
        break
    fi
    if ! kill -0 $PID_API 2>/dev/null; then
        echo "    ✗ API 进程意外退出"
        exit 1
    fi
    sleep 1
done

# ---------- 2. User UI ----------
echo "[2/3] 启动 User UI (Gradio)..."
python -m src.m4.user_ui &
PID_UI=$!
echo "    ✓ User UI PID=$PID_UI"

# ---------- 3. Admin UI ----------
echo "[3/3] 启动 Admin UI (Gradio)..."
python -m src.m4.admin_ui &
PID_ADMIN=$!
echo "    ✓ Admin UI PID=$PID_ADMIN"

echo "============================================================"
echo "  所有服务已启动。容器运行中..."
echo "============================================================"

# 任一进程退出 → 退出码即该进程退出码
wait -n
EXIT_CODE=$?
echo "[!] 检测到子进程退出 (code=$EXIT_CODE)，停止所有服务..."
exit $EXIT_CODE
