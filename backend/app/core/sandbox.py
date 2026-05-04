"""在用户代码执行场景下，通过 Docker 容器隔离运行 Python，降低任意代码执行风险。"""
import docker
import base64
import os


class CodeSandbox:
    def __init__(self):
        """初始化 Docker 客户端"""
        try:
            # 自动识别系统 Docker 环境变量
            self.client = docker.from_env()
            self.image = "python:3.10-slim"
        except Exception as e:
            print(f"--- [Sandbox] Docker 客户端初始化失败: {e} ---")

    async def execute_code(self, code: str):
        """在隔离的 Docker 容器中安全执行 Python 代码"""
        print("--- [Sandbox] 收到代码执行请求，正在启动容器 ---")
        container = None
        try:
            # 1. 使用 Base64 编码，彻底避免引号转义和多行缩进导致的语法错误
            encoded_code = base64.b64encode(code.encode('utf-8')).decode('utf-8')

            # 2. 构造指令列表，绕过 Shell 解析逻辑，提高稳定性
            # 注意：镜像内通常 'python' 指令最通用
            cmd = [
                "python",
                "-c",
                f"import base64; exec(base64.b64decode('{encoded_code}').decode('utf-8'))"
            ]

            # 3. 运行容器并设置资源隔离
            container = self.client.containers.run(
                image=self.image,
                command=cmd,
                detach=True,
                mem_limit="256m",  # 增加内存限制
                cpu_quota=50000,  # 限制 CPU 使用率 50%
                network_disabled=True  # 禁用网络连接，确保安全
            )

            # 4. 等待容器执行完成，设置 15 秒超时
            status = container.wait(timeout=15)

            # 5. 关键：同时获取标准输出和错误输出
            logs_byte = container.logs(stdout=True, stderr=True)
            logs = logs_byte.decode("utf-8").strip()

            # 6. 处理返回结果
            if status["StatusCode"] != 0:
                print(f"--- [Sandbox] 脚本运行报错 (状态码: {status['StatusCode']}) ---")
                print(f"--- [Sandbox] 详细错误日志: \n{logs} ---")
                return {
                    "status": "error",
                    "output": logs
                }

            print("--- [Sandbox] 容器代码执行成功 ---")
            return {
                "status": "success",
                "output": logs
            }

        except Exception as e:
            # 打印详细的 Python 报错堆栈，用于精准定位
            import traceback
            print("--- [Sandbox] 宿主机 Python 调用链报错: ---")
            print(traceback.format_exc())
            return {
                "status": "error",
                "output": str(e)
            }
        finally:
            # 7. 确保容器被清理，释放系统资源
            if container:
                try:
                    container.remove(force=True)
                except:
                    pass


# 初始化全局沙箱实例供 nodes.py 调用
sandbox = CodeSandbox()