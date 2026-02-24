"""企业级 RAG + Agent + API（容器入口脚本）

说明：本文件作为 docker 容器默认入口（原 666666.py 已不再使用）。
为了保持 docker-compose / Dockerfile 兼容，这里直接启动 RAG.py 的 FastAPI 应用。

注意：
- 容器内必须安装 zhi_liao_knowledge_assistant/requirements_v2.txt 的依赖
- 服务监听 0.0.0.0:8000（容器端口映射才能访问）
"""

from __future__ import annotations


def main() -> None:
    import uvicorn

    from zhi_liao_knowledge_assistant.RAG import create_app

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
