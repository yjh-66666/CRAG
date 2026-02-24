from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class EvalItem:
    question: str
    expected_sources: List[str]
    department: Optional[str]
    user_roles: List[str]
    k: int
    freshness_weight: float
    notes: str


def _load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _normalize_expected_sources(sources: Iterable[str]) -> List[str]:
    out: List[str] = []
    for s in sources:
        s = str(s).replace("\\", "/")
        out.append(s)
    return out


def _match_expected(doc_source_file: str, expected_sources: List[str]) -> bool:
    sf = (doc_source_file or "").replace("\\", "/")
    for exp in expected_sources:
        exp_n = exp.replace("\\", "/")
        if not exp_n:
            continue
        if sf.endswith(exp_n):
            return True
        if "/" not in exp_n and sf.endswith("/" + exp_n):
            return True
    return False


def _compute_mrr(rank: Optional[int]) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def _resolve_default_eval_path(eval_path: str | Path) -> Path:
    p = Path(eval_path)
    if p.exists():
        return p
    # 兼容：用户在项目根目录执行时，默认文件在包目录内
    pkg_fallback = Path(__file__).with_name(p.name)
    if pkg_fallback.exists():
        return pkg_fallback
    raise FileNotFoundError(f"评测集文件不存在: {eval_path}（也未在包内找到 {pkg_fallback}）")


def _resolve_ingest_paths(ingest_paths: List[str]) -> List[str]:
    resolved: List[str] = []
    for raw in ingest_paths:
        p = Path(raw)
        if p.exists():
            resolved.append(str(p))
            continue

        # 兼容：用户在项目根目录执行时，demo_docs 在包目录内
        fallback = Path(__file__).with_name(p.name)
        if fallback.exists():
            resolved.append(str(fallback))
            continue

        # 不存在也原样放入，让上层报错更明确
        resolved.append(str(p))

    return resolved


def evaluate(
    eval_path: str | Path,
    ingest_paths: List[str],
    k: int = 5,
    freshness_weight: float = 0.3,
    output_json: Optional[str] = None,
) -> Dict[str, Any]:
    from zhi_liao_knowledge_assistant.RAG import EnterpriseRAGSystem, RAGConfig

    eval_path_resolved = _resolve_default_eval_path(eval_path)
    ingest_paths_resolved = _resolve_ingest_paths(ingest_paths)

    cfg = RAGConfig()
    rag = EnterpriseRAGSystem(cfg)

    # 评测前自动 ingest，保证一键可复现
    rag.ingest_documents(ingest_paths_resolved, department=None, access_control=["public"], custom_metadata={})

    raw_items = _load_jsonl(eval_path_resolved)
    items: List[EvalItem] = []
    for obj in raw_items:
        items.append(
            EvalItem(
                question=str(obj.get("question", "")).strip(),
                expected_sources=_normalize_expected_sources(obj.get("expected_sources") or []),
                department=obj.get("department"),
                user_roles=list(obj.get("user_roles") or ["public"]),
                k=int(obj.get("k") or k),
                freshness_weight=float(obj.get("freshness_weight") or freshness_weight),
                notes=str(obj.get("notes") or ""),
            )
        )

    if not items:
        raise ValueError(f"评测集为空: {eval_path_resolved}")

    hit_at_k = 0
    empty_retrieval = 0
    mrr_sum = 0.0
    hit_scores: List[float] = []

    per_case: List[Dict[str, Any]] = []

    for it in items:
        if not it.question:
            continue

        docs, scores = rag.search_documents(
            it.question,
            k=it.k,
            department=it.department,
            user_roles=it.user_roles,
            freshness_weight=it.freshness_weight,
        )

        if len(docs) == 0:
            empty_retrieval += 1

        rank: Optional[int] = None
        matched = False

        for idx, d in enumerate(docs):
            sf = d.metadata.get("source_file")
            if it.expected_sources and _match_expected(str(sf or ""), it.expected_sources):
                rank = idx + 1
                matched = True
                try:
                    hit_scores.append(float(scores[idx]))
                except Exception:
                    pass
                break

        # expected_sources 为空：用于权限/部门隔离负例，未召回才算通过
        if not it.expected_sources:
            matched = len(docs) == 0
            if matched:
                rank = 1

        if matched:
            hit_at_k += 1

        mrr_sum += _compute_mrr(rank)

        per_case.append(
            {
                "question": it.question,
                "notes": it.notes,
                "department": it.department,
                "user_roles": it.user_roles,
                "k": it.k,
                "freshness_weight": it.freshness_weight,
                "expected_sources": it.expected_sources,
                "hit": bool(matched),
                "rank": rank,
                "retrieved": [
                    {
                        "ref": i + 1,
                        "source_file": d.metadata.get("source_file"),
                        "document_id": d.metadata.get("document_id"),
                        "similarity_score": float(scores[i]) if i < len(scores) else None,
                        "freshness_score": d.metadata.get("freshness_score"),
                    }
                    for i, d in enumerate(docs)
                ],
            }
        )

    denom = len(per_case) if per_case else len(items)
    recall_at_k = hit_at_k / float(denom) if denom else 0.0
    mrr = mrr_sum / float(denom) if denom else 0.0
    empty_rate = empty_retrieval / float(denom) if denom else 0.0

    summary: Dict[str, Any] = {
        "eval_set": str(eval_path_resolved),
        "ingest_paths": ingest_paths_resolved,
        "cases": denom,
        "k": k,
        "freshness_weight": freshness_weight,
        "metrics": {
            "recall_at_k": recall_at_k,
            "mrr": mrr,
            "empty_retrieval_rate": empty_rate,
            "hit_count": hit_at_k,
            "empty_retrieval_count": empty_retrieval,
        },
        "hit_score_stats": {
            "count": len(hit_scores),
            "min": min(hit_scores) if hit_scores else None,
            "max": max(hit_scores) if hit_scores else None,
            "avg": (sum(hit_scores) / len(hit_scores)) if hit_scores else None,
        },
        "cases_detail": per_case,
    }

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="离线检索评测：Recall@K / MRR / 空召回率")
    p.add_argument("--eval", default="evaluation_set.jsonl", help="评测集 jsonl 路径（默认会尝试从包目录内回退查找）")
    p.add_argument("--ingest", nargs="+", default=["demo_docs"], help="评测前 ingest 的目录/文件列表（默认会尝试从包目录内回退查找）")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--freshness-weight", type=float, default=0.3)
    p.add_argument("--out", default=None, help="输出 json 文件路径")

    args = p.parse_args()

    res = evaluate(
        eval_path=args.eval,
        ingest_paths=list(args.ingest),
        k=int(args.k),
        freshness_weight=float(args.freshness_weight),
        output_json=args.out,
    )

    print("=== Retrieval Eval Summary ===")
    print(json.dumps({"metrics": res["metrics"], "hit_score_stats": res["hit_score_stats"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
