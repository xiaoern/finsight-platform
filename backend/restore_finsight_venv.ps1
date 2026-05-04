# 在误于「主」虚拟环境安装 RAGAS 后，恢复与 requirements.txt 一致的 LangChain / LangGraph 版本。
# 用法（已激活 finsight 等主 venv，且在 backend 目录）:
#   .\restore_finsight_venv.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Uninstalling RAGAS / langchain-classic / 新版 LangGraph (if present)..." -ForegroundColor Yellow
pip uninstall -y ragas instructor langchain-classic 2>$null
pip uninstall -y langgraph-prebuilt langgraph langgraph-checkpoint 2>$null

Write-Host "Reinstalling pinned deps from requirements.txt..." -ForegroundColor Cyan
pip install -r requirements.txt --force-reinstall --no-cache-dir

Write-Host "Pinning langgraph-checkpoint for checkpoint-postgres..." -ForegroundColor Cyan
pip install "langgraph-checkpoint>=1.0.11,<2.0.0"

Write-Host "pip check:" -ForegroundColor Green
pip check

Write-Host "Done." -ForegroundColor Green
