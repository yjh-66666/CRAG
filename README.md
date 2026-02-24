# 铁路标准智能体问答机器人 (CRAG + MinerU)

本项目是针对“智能体实习生”岗位作业的实现，核心目标是复现 **Corrective Retrieval-Augmented Generation (CRAG)** 论文思想，并结合 **MinerU2.5** 进行铁路标准 PDF 的结构化解析与问答。

## 🌟 核心特性

1.  **CRAG 算法实现**：
    *   **检索评估 (Evaluator)**：对检索到的文档进行质量评估，返回 `Correct`, `Incorrect`, `Ambiguous` 三种状态。
    *   **纠错机制 (Action Trigger)**：根据评估结果触发不同动作：
        *   `Correct`：执行内部知识精炼（Decompose-Filter-Recompose）。
        *   `Incorrect`：判定库内知识不可靠，触发纠错分支（模拟外部/全局知识补充）。
        *   `Ambiguous`：结合内部参考与外部补充信息。
2.  **MinerU 结构化解析**：
    *   支持铁路标准文档的 **1, 1.1, 1.1.1** 多级标题识别。
    *   在索引入库时保留 `title_path` 元数据，实现精准的“层级上下文”检索。
3.  **对比实验系统**：
    *   提供一键式 `run_eval.py` 脚本，对比普通 RAG 与 CRAG 在鲁棒性、准确度上的差异。
4.  **本地/离线支持**：
    *   支持加载本地 BGE Embedding 模型（如 `bge-small-zh-v1.5`）。
    *   生成模型对接 DeepSeek V3.2 (OpenAI 兼容接口)。

## 📁 目录结构

```text
zhi_liao_knowledge_assistant/
├── RAGplus.py              # 主程序 (CLI 机器人入口)
├── run_eval.py             # RAG vs CRAG 自动化对比评测
├── requirements.txt        # 环境依赖清单
├── .env.example            # 环境变量示例
├── data/
│   └── railway_standards/  # 存放铁路标准 PDF 文件 (2025/2026年第x号)
├── models/
│   ├── bge-small-zh-v1.5/  # 本地 Embedding 模型目录
│   └── MinerU2.5-2509-1.2B/ # MinerU 模型目录
└── output/
    ├── mineru/             # 解析中间产物
    └── eval_report.json    # 评测结果报告
```

## 🚀 快速开始

### 1. 环境准备 (Anaconda)

```bash
conda create -n crag-rag python=3.10 -y
conda activate crag-rag
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 配置配置

1.  复制 `.env.example` 为 `.env`。
2.  填入你的 `OPENAI_API_KEY` (DeepSeek) 以及本地模型路径。

### 3. 文档入库与问答

```bash
python RAGplus.py
```
*   输入 `ingest`：解析 `data/railway_standards` 下的 PDF。
*   输入 `crag <问题>`：体验带纠错增强的问答。
*   输入 `rag <问题>`：对比普通 RAG 效果。

### 4. 运行对比评测

```bash
python run_eval.py
```
执行后查看 `output/eval_report.json`。

## 📊 RAG vs CRAG 对比分析

*   **普通 RAG**：在检索到无关行业（如“拼块地毯”）的内容时，容易被误导并输出看似合理但错误的回答。
*   **CRAG**：通过 Evaluator 判定检索质量。当问题不在标准库内或检索噪声过大时，会触发 `Incorrect` 动作并进行纠错提示，有效降低了幻觉率。

## 🛠️ 技术细节

*   **Embedding**: Bge-small-zh-v1.5 (Local)
*   **VectorStore**: ChromaDB
*   **LLM**: DeepSeek V3.2
*   **PDF Parser**: 基于 MinerU 逻辑的标题层级提取算法

---
*本项目使用 AI Agent (Cursor) 辅助开发。*
