@echo off
chcp 65001 >nul
echo ============================================
echo  FUSE 4类掩码方案 - 训练
echo ============================================
echo.
echo 意图: 4类(投诉/咨询/建议/表扬) + 其它=-100掩码
echo 情感: 6类细粒度 + 3类粗粒度
echo 模型: bert-base-chinese MTL双头
echo.

cd /d "H:\AI chat\FUSE\4类掩码"
python train.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] 训练失败！请检查日志。
    pause
    exit /b 1
)

echo.
echo ============================================
echo  训练完成！模型保存在 checkpoints\ 目录
echo ============================================
pause
