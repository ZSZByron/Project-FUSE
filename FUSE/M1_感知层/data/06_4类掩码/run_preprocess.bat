@echo off
chcp 65001 >nul
echo ============================================
echo  FUSE 4类掩码方案 - 数据预处理
echo ============================================
echo.
echo 正在将 balanced_v6.jsonl 转换为 4类掩码格式...
echo 其它类意图将被掩码为 -100
echo.

cd /d "H:\AI chat\FUSE\4类掩码"
python preprocess_4class.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] 数据预处理失败！请检查日志。
    pause
    exit /b 1
)

echo.
echo ============================================
echo  预处理完成！输出文件：
echo    data\train.jsonl
echo    data\val.jsonl
echo    data\test.jsonl
echo ============================================
echo.
echo 下一步: 运行 run_train.bat 开始训练
pause
