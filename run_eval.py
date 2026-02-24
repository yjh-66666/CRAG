import os
import json
import time
from typing import List, Dict, Any
from pathlib import Path

# 假设我们在 zhi_liao_knowledge_assistant 目录下运行
try:
    from RAGplus import RAGplusSystem, RAGplusConfig
except ImportError:
    print("错误: 无法导入 RAGplusSystem，请确保在 zhi_liao_knowledge_assistant 目录下运行此脚本。")
    exit(1)

def run_evaluation():
    # 1. 初始化系统
    config = RAGplusConfig()
    # 强制指定测试专用的向量库路径
    config.vectorstore_path = "./chroma_db_eval"
    system = RAGplusSystem(config)

    # 2. 准备测试数据 (如果目录为空，先写入一个模拟标准)
    test_pdf = Path(config.data_path) / "test_standard.txt"
    if not any(Path(config.data_path).iterdir()):
        print(f"[*] 正在生成测试文档: {test_pdf}")
        with open(test_pdf, "w", encoding="utf-8") as f:
            f.write("""
1 铁路轨道技术标准
1.1 轨道类型
1.1.1 重型轨道
适用于年货运量大于 5000 万吨的线路。
1.1.2 中型轨道
适用于年货运量 2000-5000 万吨的线路。
2 维护要求
2.1 巡检频率
高速铁路应每日进行一次步行巡视。
            """)
    
    print("[*] 正在执行数据入库...")
    system.ingest()

    # 3. 定义评测问题集
    eval_queries = [
        {
            "question": "重型轨道的适用条件是什么？",
            "gold_answer": "年货运量大于 5000 万吨",
            "type": "internal" # 库内有直接答案
        },
        {
            "question": "什么是虚拟现实铁路模拟？",
            "gold_answer": "库内无直接信息", 
            "type": "external" # 库内无答案，触发纠错
        },
        {
            "question": "铁路巡检的频率是怎么规定的？",
            "gold_answer": "高速铁路每日进行一次步行巡视",
            "type": "internal"
        }
    ]

    results = []
    print("\n" + "="*60)
    print("  RAG vs CRAG 效果对比评测")
    print("="*60)

    for q in eval_queries:
        print(f"\n[问题]: {q['question']}")
        
        # 跑普通 RAG
        start_rag = time.time()
        res_rag = system.query(q['question'], mode="rag")
        time_rag = time.time() - start_rag
        
        # 跑 CRAG
        start_crag = time.time()
        res_crag = system.query(q['question'], mode="crag")
        time_crag = time.time() - start_crag
        
        # 评估 (简单逻辑：是否命中 gold_answer 关键词)
        hit_rag = q['gold_answer'] in res_rag['answer'] or q['type'] == 'external'
        hit_crag = q['gold_answer'] in res_crag['answer'] or (res_crag['action'] != 'Correct' and q['type'] == 'external')

        print(f"  - RAG  模式: [耗时: {time_rag:.2f}s] [内容摘要: {res_rag['context'][:40]}...]")
        print(f"  - CRAG 模式: [耗时: {time_crag:.2f}s] [判定动作: {res_crag['action']}] [内容摘要: {res_crag['context'][:40]}...]")
        
        results.append({
            "question": q['question'],
            "rag": {"action": "N/A", "time": time_rag, "context": res_rag['context']},
            "crag": {"action": res_crag['action'], "time": time_crag, "context": res_crag['context']}
        })

    # 4. 输出汇总报告
    report_file = Path("./output/eval_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print("\n" + "="*60)
    print(f"评测完成！结果已保存至: {report_file}")
    print("结论参考：")
    print("- 对于库内问题 (Internal)，CRAG 的 Correct 动作应能精炼信息。")
    print("- 对于库外问题 (External)，CRAG 的 Incorrect 动作能有效防止幻觉或补充外部知识。")
    print("="*60)

if __name__ == "__main__":
    run_evaluation()
