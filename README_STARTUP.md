# 一键启动脚本

在项目根目录运行：

```powershell
.\start.ps1
```

启动后端需要你当前终端处于 `conda activate finsight` 的环境中（确保 `uvicorn` 等依赖已安装并在 PATH 里）。

端口默认：
- 后端：`8000`
- 前端：`3000`

如需指定端口：

```powershell
.\start.ps1 -BackendPort 8000 -FrontendPort 3000
```

日志位置：
- `logs\backend.log`（stdout）
- `logs\backend.err.log`（stderr）
- `logs\frontend.log`（stdout）
- `logs\frontend.err.log`（stderr）

