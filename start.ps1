param(
  [int]$BackendPort = 8000,
  [int]$FrontendPort = 3000,
  [string]$BackendCondaEnv = "finsight"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"

$backendLog = Join-Path $root "logs\backend.log"
$backendErrLog = Join-Path $root "logs\backend.err.log"
$frontendLog = Join-Path $root "logs\frontend.log"
$frontendErrLog = Join-Path $root "logs\frontend.err.log"

New-Item -ItemType Directory -Force -Path (Join-Path $root "logs") | Out-Null

Write-Host "Starting FinSight Platform..." -ForegroundColor Cyan
Write-Host "Backend:   http://localhost:$BackendPort" -ForegroundColor Cyan
Write-Host "Frontend: http://localhost:$FrontendPort" -ForegroundColor Cyan

if (-not (Test-Path (Join-Path $backendDir ".env"))) {
  throw "未找到后端环境文件：$backendDir\.env"
}

if (-not (Test-Path $backendDir)) { throw "未找到后端目录：$backendDir" }
if (-not (Test-Path $frontendDir)) { throw "未找到前端目录：$frontendDir" }

# 1) 启动后端（FastAPI + uvicorn）
Write-Host "Launching backend..." -ForegroundColor Yellow
$backendCmdString = "python -m uvicorn app.main:app --host 0.0.0.0 --port $BackendPort --reload"
Start-Process -FilePath "cmd.exe" `
  -ArgumentList "/c", $backendCmdString `
  -WorkingDirectory $backendDir `
  -RedirectStandardOutput $backendLog `
  -RedirectStandardError $backendErrLog `
  -NoNewWindow | Out-Null

# 2) 启动前端（Next.js）
Write-Host "Launching frontend..." -ForegroundColor Yellow
$frontendCmdString = "npm run dev -- --port $FrontendPort"
Start-Process -FilePath "cmd.exe" `
  -ArgumentList "/c", $frontendCmdString `
  -WorkingDirectory $frontendDir `
  -RedirectStandardOutput $frontendLog `
  -RedirectStandardError $frontendErrLog `
  -NoNewWindow | Out-Null

Write-Host "Launched. Waiting a few seconds..." -ForegroundColor Cyan
Start-Sleep -Seconds 5

Write-Host "If ports are not ready yet, check logs:" -ForegroundColor Cyan
Write-Host "  Backend stdout: $backendLog" -ForegroundColor Cyan
Write-Host "  Backend stderr: $backendErrLog" -ForegroundColor Cyan
Write-Host "  Frontend stdout: $frontendLog" -ForegroundColor Cyan
Write-Host "  Frontend stderr: $frontendErrLog" -ForegroundColor Cyan
Write-Host ""
Write-Host "说明: 后端日志已重定向到上述文件，本窗口不会显示 print/SQLAlchemy 等输出。" -ForegroundColor Yellow
Write-Host "  实时查看后端: Get-Content -Path '$backendLog' -Wait -Tail 80" -ForegroundColor Gray
Write-Host "  若要在当前终端直接看日志，请另开窗口进入 backend 目录手动运行:" -ForegroundColor Gray
Write-Host "  python -m uvicorn app.main:app --host 0.0.0.0 --port $BackendPort --reload" -ForegroundColor Gray

