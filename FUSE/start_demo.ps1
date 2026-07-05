# M4 Demo 启动脚本
# ⚠️ workers=1 是硬性约束（内存缓存不跨进程共享）

$ErrorActionPreference = "Stop"

Write-Host "=== Starting FUSE M4 Demo ===" -ForegroundColor Green
Write-Host "API will run on port 8000 (workers=1)" -ForegroundColor Cyan
Write-Host "User UI will run on port 7860" -ForegroundColor Cyan
Write-Host "Admin UI will run on port 7861" -ForegroundColor Cyan
Write-Host ""

# Change to FUSE directory
$originalPath = Get-Location
try {
    Set-Location "FUSE"
    Write-Host "Working directory: $(Get-Location)" -ForegroundColor Gray
    Write-Host ""

    # Start API server
    Write-Host "[1/3] Starting API server..." -ForegroundColor Yellow
    $apiProcess = Start-Process python -ArgumentList "-m", "uvicorn", "src.m4.api:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1" -PassThru -NoNewWindow
    Start-Sleep -Seconds 3
    Write-Host "✓ API server started (PID: $($apiProcess.Id))" -ForegroundColor Green
    Write-Host ""

    # Start user UI
    Write-Host "[2/3] Starting User UI..." -ForegroundColor Yellow
    $uiProcess = Start-Process python -ArgumentList "-m", "src.m4.user_ui" -PassThru -NoNewWindow
    Start-Sleep -Seconds 2
    Write-Host "✓ User UI started (PID: $($uiProcess.Id))" -ForegroundColor Green
    Write-Host ""

    # Start admin UI
    Write-Host "[3/3] Starting Admin UI..." -ForegroundColor Yellow
    $adminProcess = Start-Process python -ArgumentList "-m", "src.m4.admin_ui" -PassThru -NoNewWindow
    Start-Sleep -Seconds 1
    Write-Host "✓ Admin UI started (PID: $($adminProcess.Id))" -ForegroundColor Green
    Write-Host ""

    Write-Host "=== Demo Running ===" -ForegroundColor Green
    Write-Host "API:    http://127.0.0.1:8000/health" -ForegroundColor White
    Write-Host "User:   http://127.0.0.1:7860" -ForegroundColor White
    Write-Host "Admin:  http://127.0.0.1:7861" -ForegroundColor White
    Write-Host ""
    Write-Host "Press Ctrl+C to stop all services." -ForegroundColor Yellow

    # Wait for API process (main process)
    try {
        Wait-Process -Id $apiProcess.Id
    } finally {
        Write-Host ""
        Write-Host "=== Stopping services ===" -ForegroundColor Yellow
        
        # Stop all processes
        Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
        Stop-Process -Id $uiProcess.Id -Force -ErrorAction SilentlyContinue
        Stop-Process -Id $adminProcess.Id -Force -ErrorAction SilentlyContinue
        
        Write-Host "✓ All services stopped" -ForegroundColor Green
    }
}
finally {
    Set-Location $originalPath
}