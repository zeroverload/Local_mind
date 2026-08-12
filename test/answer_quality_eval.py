"""端到端回答质量评测（升级⑦）。

量化升级后整条链路的效果：
    动态路由 → 混合检索 → (充分性判断 + 二次检索) → 流式生成 → 接地校验

指标：
    - 路由分布 / 路由准确率（数据集提供 expected_intent 时）
    - 检索命中率（与检索评测对齐）
    - 接地率 (grounded_rate) 与平均接地置信 (avg_confidence)：直接对应升级④ GroundingGuardian
    - 答案关键词命中率：答案是否覆盖了期望关键信息

重要：
    - 真实质量评测请用 --provider ollama（需本地模型可用），此时接地置信来自真实模型判断。
    - --provider mock 仅用于验证端到端链路连通（回答/接地为规则化产出，置信无区分度）。
    - --provider openai 走 OpenAI 兼容协议，由环境变量 AI_API_BASE / AI_API_KEY 控制。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
for _p in (str(PROJECT_DIR), str(TEST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import retrieval_eval as reval  # 复用 dummy streamlit / load_app / build_session / keyword_match_ratio


def evaluate(
    dataset: Sequence[Dict[str, Any]],
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
    top_k: int,
    provider: str,
) -> List[Dict[str, Any]]:
    app = reval.load_app()
    if provider == "mock":
        app.set_provider("mock", "mock", "", "")
    elif provider == "openai":
        app.set_provider(
            "openai",
            os.environ.get("CHAT_MODEL_ID", "gpt-4o-mini"),
            os.environ.get("AI_API_BASE", "https://api.openai.com/v1"),
            os.environ.get("AI_API_KEY", ""),
        )

    rows: List[Dict[str, Any]] = []
    for sample in dataset:
        question = sample["question"]
        expected_keywords = sample.get("expected_keywords", [])
        expected_source = sample.get("expected_source")
        keyword_threshold = float(sample.get("keyword_threshold", 0.5))
        require_source = bool(sample.get("require_source", False))
        expected_intent = sample.get("expected_intent")

        session = reval.build_session(sample)
        start = time.perf_counter()
        prepared = app.prepare_response(
            query=question,
            session=session,
            vdb=vdb,
            bm25=bm25,
            bm25_chunks=bm25_chunks,
            router_enabled=True,
            enable_sufficiency=True,
            enable_grounding=False,  # grounding 单独跑，避免重复生成
        )
        intent = prepared["intent"]
        retrieved = prepared["retrieved"]
        if prepared.get("direct"):
            answer = prepared["direct"]
        else:
            answer = "".join(app.stream_response(prepared["messages"]))
        latency = time.perf_counter() - start

        if retrieved:
            grounding = app.grounding_guardian(question, answer, retrieved)
        else:
            grounding = {"grounded": False, "confidence": 0.0, "reason": "无召回笔记，回答未基于本地知识库支撑"}

        answer_kw = reval.keyword_match_ratio(answer, expected_keywords)

        rows.append({
            "question": question,
            "category": sample.get("category", "default"),
            "intent": intent,
            "expected_intent": expected_intent,
            "routing_correct": (intent == expected_intent) if expected_intent else None,
            "retrieved_count": len(retrieved),
            "retrieval_hit": any(
                reval.is_relevant(it, expected_keywords, expected_source, keyword_threshold, require_source)
                for it in retrieved
            ),
            "grounded": bool(grounding.get("grounded")),
            "confidence": round(float(grounding.get("confidence", 0.0)), 4),
            "answer_keyword_hit_rate": round(answer_kw, 4),
            "answer_len": len(answer),
            "latency_sec": round(latency, 4),
        })
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    intent_counts: Dict[str, int] = {}
    for r in rows:
        intent_counts[r["intent"]] = intent_counts.get(r["intent"], 0) + 1
    routing_correct = [r["routing_correct"] for r in rows if r["routing_correct"] is not None]
    return {
        "total": total,
        "intent_distribution": intent_counts,
        "routing_accuracy": round(sum(1 for c in routing_correct if c) / max(len(routing_correct), 1), 4)
        if routing_correct else None,
        "retrieval_hit_rate": round(sum(1 for r in rows if r["retrieval_hit"]) / max(total, 1), 4),
        "grounded_rate": round(sum(1 for r in rows if r["grounded"]) / max(total, 1), 4),
        "avg_confidence": round(statistics.mean(r["confidence"] for r in rows), 4) if rows else 0.0,
        "avg_answer_keyword_hit_rate": round(statistics.mean(r["answer_keyword_hit_rate"] for r in rows), 4)
        if rows else 0.0,
        "avg_latency_sec": round(statistics.mean(r["latency_sec"] for r in rows), 4) if rows else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end answer quality evaluation for Local Mind.")
    parser.add_argument("--dataset", default="test/eval_dataset.json", help="Evaluation dataset JSON.")
    parser.add_argument("--top-k", type=int, default=4, help="Final retrieved chunks per query.")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "mock", "openai"])
    parser.add_argument("--output", help="Optional output JSON path.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve() if Path(args.dataset).is_absolute() else (PROJECT_DIR / args.dataset).resolve()
    dataset = reval.load_dataset(dataset_path)

    app = reval.load_app()
    notes = app.load_notes()
    bm25, bm25_chunks = app.build_bm25_index(notes)
    vdb = app.load_vector_db()

    print(f"\n=== END-TO-END QUALITY EVAL (provider={args.provider}) ===")
    print(f"notes={len(notes)} chunks={len(bm25_chunks)} bm25={bm25 is not None} vdb={vdb is not None}")

    rows = evaluate(dataset, vdb, bm25, bm25_chunks, args.top_k, args.provider)
    summary = summarize(rows)

    print(f"total: {summary['total']}")
    print(f"intent_distribution: {summary['intent_distribution']}")
    if summary["routing_accuracy"] is not None:
        print(f"routing_accuracy: {summary['routing_accuracy']:.2%}")
    print(f"retrieval_hit_rate: {summary['retrieval_hit_rate']:.2%}")
    print(f"grounded_rate: {summary['grounded_rate']:.2%}")
    print(f"avg_confidence: {summary['avg_confidence']:.4f}")
    print(f"avg_answer_keyword_hit_rate: {summary['avg_answer_keyword_hit_rate']:.2%}")
    print(f"avg_latency_sec: {summary['avg_latency_sec']}")

    results = {"provider": args.provider, "summary": summary, "details": rows}
    if args.output:
        out_path = Path(args.output).resolve()
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
