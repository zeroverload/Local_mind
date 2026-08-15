from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent


class _DummySessionState(dict):
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value) -> None:
        self[key] = value


class _DummyContext:
    def __enter__(self) -> "_DummyContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def metric(self, *args, **kwargs) -> None:
        return None

    def markdown(self, *args, **kwargs) -> None:
        return None

    def caption(self, *args, **kwargs) -> None:
        return None

    def write(self, *args, **kwargs) -> None:
        return None


class _DummyStreamlitModule:
    def __init__(self) -> None:
        self.session_state = _DummySessionState()
        self.sidebar = _DummyContext()

    def cache_resource(self, func=None, **kwargs):
        if func is None:
            def decorator(inner):
                return inner
            return decorator
        return func

    def set_page_config(self, *args, **kwargs) -> None:
        return None

    def title(self, *args, **kwargs) -> None:
        return None

    def caption(self, *args, **kwargs) -> None:
        return None

    def subheader(self, *args, **kwargs) -> None:
        return None

    def text_input(self, *args, **kwargs) -> str:
        return ""

    def text_area(self, *args, **kwargs) -> str:
        return ""

    def file_uploader(self, *args, **kwargs):
        return []

    def button(self, *args, **kwargs) -> bool:
        return False

    def checkbox(self, *args, **kwargs):
        return False

    def divider(self, *args, **kwargs) -> None:
        return None

    def columns(self, n: int):
        return [_DummyContext() for _ in range(n)]

    def warning(self, *args, **kwargs) -> None:
        return None

    def error(self, *args, **kwargs) -> None:
        return None

    def success(self, *args, **kwargs) -> None:
        return None

    def rerun(self, *args, **kwargs) -> None:
        return None

    def chat_message(self, *args, **kwargs) -> _DummyContext:
        return _DummyContext()

    def markdown(self, *args, **kwargs) -> None:
        return None

    def chat_input(self, *args, **kwargs):
        return None

    def expander(self, *args, **kwargs) -> _DummyContext:
        return _DummyContext()

    def spinner(self, *args, **kwargs) -> _DummyContext:
        return _DummyContext()

    def selectbox(self, *args, **kwargs):
        return ""

    def info(self, *args, **kwargs) -> None:
        return None

    def toast(self, *args, **kwargs) -> None:
        return None


app = None


def load_app():
    global app
    if app is not None:
        return app

    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))

    try:
        import local_mind as imported_app
    except ModuleNotFoundError as exc:
        if exc.name == "streamlit":
            sys.modules["streamlit"] = _DummyStreamlitModule()
            import local_mind as imported_app
        else:
            raise

    app = imported_app
    return app


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dataset file must be a JSON array.")
    return data


def keyword_match_ratio(text: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return 1.0
    value = text or ""
    matched = sum(1 for keyword in keywords if keyword and keyword in value)
    return matched / max(len(keywords), 1)


def is_relevant(
    item: Dict[str, Any],
    expected_keywords: Sequence[str],
    expected_source: Optional[str],
    keyword_threshold: float = 0.5,
    require_source: bool = False,
) -> bool:
    source = item.get("source") or ""
    text = item.get("text") or ""
    keyword_ok = keyword_match_ratio(text, expected_keywords) >= keyword_threshold
    if require_source and expected_source:
        return keyword_ok and (expected_source in source)
    return keyword_ok


def source_hit(retrieved: Sequence[Dict[str, Any]], expected_source: Optional[str]) -> bool:
    if not expected_source:
        return False
    return any(expected_source in (item.get("source") or "") for item in retrieved)


def keyword_hit(retrieved: Sequence[Dict[str, Any]], expected_keywords: Sequence[str]) -> bool:
    return any(keyword_match_ratio(item.get("text", ""), expected_keywords) >= 0.5 for item in retrieved)


def reciprocal_rank(
    retrieved: Sequence[Dict[str, Any]],
    expected_keywords: Sequence[str],
    expected_source: Optional[str],
    keyword_threshold: float = 0.5,
    require_source: bool = False,
) -> float:
    for idx, item in enumerate(retrieved, 1):
        if is_relevant(item, expected_keywords, expected_source, keyword_threshold, require_source):
            return 1.0 / idx
    return 0.0


# 升级⑦：Recall@K / Precision@K / nDCG@K 所需的相关性指标
RANK_KS = [1, 3, 5]  # 截断位置（K 超过 top_k 时会自动跳过）


def _chunk_id(item: Dict[str, Any]) -> Tuple[Any, Any, str]:
    return (item.get("note_id"), item.get("chunk_id"), (item.get("text", "") or "")[:60])


def _relevant_id_set(pool: Sequence[Dict[str, Any]]) -> set:
    return {_chunk_id(c) for c in pool}


def precision_at_k(retrieved: Sequence[Dict[str, Any]], relevant_pool: Sequence[Dict[str, Any]], k: int) -> float:
    """Precision@K = 前 K 个召回中相关文档数 / K。"""
    rel_set = _relevant_id_set(relevant_pool)
    top = retrieved[:k]
    hits = sum(1 for it in top if _chunk_id(it) in rel_set)
    return hits / max(k, 1)


def recall_at_k(retrieved: Sequence[Dict[str, Any]], relevant_pool: Sequence[Dict[str, Any]], k: int) -> float:
    """Recall@K = 前 K 个召回中相关文档数 / 总相关文档数。"""
    rel_set = _relevant_id_set(relevant_pool)
    if not rel_set:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for it in top if _chunk_id(it) in rel_set)
    return hits / len(rel_set)


def ndcg_at_k(retrieved: Sequence[Dict[str, Any]], relevant_pool: Sequence[Dict[str, Any]], k: int) -> float:
    """nDCG@K：基于二元相关性的归一化折损累计增益。"""
    rel_set = _relevant_id_set(relevant_pool)
    dcg = 0.0
    for i, it in enumerate(retrieved[:k], 1):
        rel = 1.0 if _chunk_id(it) in rel_set else 0.0
        dcg += rel / math.log2(i + 1)
    if not rel_set:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel_set), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _rank_metrics(retrieved: Sequence[Dict[str, Any]], relevant_pool: Sequence[Dict[str, Any]], ks: Sequence[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in ks:
        out[f"pr@{k}"] = round(precision_at_k(retrieved, relevant_pool, k), 4)
        out[f"recall@{k}"] = round(recall_at_k(retrieved, relevant_pool, k), 4)
        out[f"ndcg@{k}"] = round(ndcg_at_k(retrieved, relevant_pool, k), 4)
    return out


def build_session(sample: Dict[str, Any]) -> Dict[str, Any]:
    session = {
        "messages": [],
        "summary": sample.get("session_summary", "") or "",
        "turn_count": 0,
        "rewrite_cache": {},
    }
    for msg in sample.get("session_messages", []) or []:
        role = (msg.get("role") or "").strip()
        content = (msg.get("content") or "").strip()
        if role and content:
            session["messages"].append({"role": role, "content": content})
    session["turn_count"] = len(session["messages"]) // 2
    return session


def run_bm25_only(question: str, bm25: Any, bm25_chunks: Sequence[Dict[str, Any]], top_k: int) -> Tuple[str, List[Dict[str, Any]]]:
    app_module = load_app()
    if bm25 is not None:
        return question, list(app_module.bm25_search(bm25, bm25_chunks, question, top_k))
    return question, list(app_module.keyword_fallback_retrieve(bm25_chunks, [question], top_k))


def run_hybrid_no_rewrite(
    question: str,
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    app_module = load_app()
    return question, list(app_module.hybrid_retrieve(vdb, bm25, bm25_chunks, question, top_k))


def run_pipeline(
    sample: Dict[str, Any],
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    app_module = load_app()
    question = sample["question"]
    session = build_session(sample)
    rewritten = app_module.rewrite_query(question, session)

    query_candidates: List[str] = [rewritten]
    if rewritten != question:
        query_candidates.append(question)

    merged: Dict[str, Dict[str, Any]] = {}
    for candidate in query_candidates:
        for item in app_module.hybrid_retrieve(vdb, bm25, bm25_chunks, candidate, top_k):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            if key not in merged or item.get("score", 0.0) > merged[key].get("score", 0.0):
                merged[key] = item

    if not merged:
        for item in app_module.keyword_fallback_retrieve(bm25_chunks, query_candidates, top_k):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            merged[key] = item

    retrieved = sorted(merged.values(), key=lambda row: row.get("score", 0.0), reverse=True)[:top_k]
    return rewritten, retrieved


def evaluate_mode(
    mode: str,
    dataset: Sequence[Dict[str, Any]],
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
    top_k: int,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    effective_ks = [k for k in RANK_KS if k <= top_k]

    # 检索评测只统计有明确来源的知识类样本：CHAT 闲聊无 expected_source / 关键词，
    # 空关键词会让 is_relevant 恒真（虚假命中），并把整个语料库当成相关集，污染 Recall@K 等指标。
    dataset = [s for s in dataset if s.get("expected_source")]

    for sample in dataset:
        question = sample["question"]
        expected_keywords = sample.get("expected_keywords", [])
        expected_source = sample.get("expected_source")
        keyword_threshold = float(sample.get("keyword_threshold", 0.5))
        require_source = bool(sample.get("require_source", False))

        start = time.perf_counter()
        if mode == "bm25_only":
            rewritten_query, retrieved = run_bm25_only(question, bm25, bm25_chunks, top_k)
        elif mode == "hybrid_no_rewrite":
            rewritten_query, retrieved = run_hybrid_no_rewrite(question, vdb, bm25, bm25_chunks, top_k)
        elif mode == "pipeline":
            rewritten_query, retrieved = run_pipeline(sample, vdb, bm25, bm25_chunks, top_k)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        latency = time.perf_counter() - start

        # Recall@K / Precision@K / nDCG@K 的 ground-truth 相关集：用严格口径（来源匹配 且 命中 ≥50% 期望关键词），
        # 避免把整篇源文档所有片段都当"相关"（否则分母巨大、Recall 被稀释成个位数）。
        relevant_pool = [
            c for c in bm25_chunks
            if is_relevant(c, expected_keywords, expected_source, 0.5, require_source)
        ]
        retrieval_ok = any(
            is_relevant(item, expected_keywords, expected_source, keyword_threshold, require_source)
            for item in retrieved
        )
        row = {
            "question": question,
            "category": sample.get("category", "default"),
            "rewritten_query": rewritten_query,
            "retrieved_count": len(retrieved),
            "retrieval_hit": retrieval_ok,
            "source_hit": source_hit(retrieved, expected_source),
            "keyword_hit": keyword_hit(retrieved, expected_keywords),
            "reciprocal_rank": round(
                reciprocal_rank(retrieved, expected_keywords, expected_source, keyword_threshold, require_source),
                4,
            ),
            "latency_sec": round(latency, 4),
            **_rank_metrics(retrieved, relevant_pool, effective_ks),
            "top_source": retrieved[0].get("source", "") if retrieved else "",
            "top_match": retrieved[0].get("match", "") if retrieved else "",
            "vector_in_final": any("vector" in (item.get("modes") or set()) for item in retrieved),
            "fallback_in_final": any("keyword_fallback" in (item.get("modes") or set()) for item in retrieved),
        }
        rows.append(row)

    total = len(rows)
    result = {
        "mode": mode,
        "total": total,
        "retrieval_hit_rate": round(sum(1 for row in rows if row["retrieval_hit"]) / max(total, 1), 4),
        "source_hit_rate": round(sum(1 for row in rows if row["source_hit"]) / max(total, 1), 4),
        "keyword_hit_rate": round(sum(1 for row in rows if row["keyword_hit"]) / max(total, 1), 4),
        "mrr": round(statistics.mean(row["reciprocal_rank"] for row in rows), 4) if rows else 0.0,
        "avg_latency_sec": round(statistics.mean(row["latency_sec"] for row in rows), 4) if rows else 0.0,
        "avg_retrieved_count": round(statistics.mean(row["retrieved_count"] for row in rows), 4) if rows else 0.0,
        "vector_contribution_rate": round(sum(1 for row in rows if row["vector_in_final"]) / max(total, 1), 4),
        "fallback_usage_rate": round(sum(1 for row in rows if row["fallback_in_final"]) / max(total, 1), 4),
        "rewrite_changed_rate": round(
            sum(1 for row in rows if row["rewritten_query"] and row["rewritten_query"] != row["question"]) / max(total, 1),
            4,
        ),
        "details": rows,
    }
    # 升级⑦：将 per-row 的 rank 指标（Recall@K / Precision@K / nDCG@K）聚合进输出，
    # 否则这些指标只在内存中计算、从不落盘，README 宣称的排序指标会变成空谈。
    rank_summary = summarize_rows(mode, rows)
    for key, val in rank_summary.items():
        if key not in ("mode", "total"):
            result[key] = val
    return result


def summarize_delta(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, float]:
    return {
        "retrieval_hit_rate_delta": round(right["retrieval_hit_rate"] - left["retrieval_hit_rate"], 4),
        "source_hit_rate_delta": round(right["source_hit_rate"] - left["source_hit_rate"], 4),
        "keyword_hit_rate_delta": round(right["keyword_hit_rate"] - left["keyword_hit_rate"], 4),
        "mrr_delta": round(right["mrr"] - left["mrr"], 4),
        "avg_latency_sec_delta": round(right["avg_latency_sec"] - left["avg_latency_sec"], 4),
        "avg_retrieved_count_delta": round(right["avg_retrieved_count"] - left["avg_retrieved_count"], 4),
        "vector_contribution_rate_delta": round(right["vector_contribution_rate"] - left["vector_contribution_rate"], 4),
        "fallback_usage_rate_delta": round(right["fallback_usage_rate"] - left["fallback_usage_rate"], 4),
        "rewrite_changed_rate_delta": round(right["rewrite_changed_rate"] - left["rewrite_changed_rate"], 4),
    }
    for k in RANK_KS:
        for prefix in ("precision", "recall", "ndcg"):
            key = f"{prefix}@{k}"
            if key in left and key in right:
                delta[f"{key}_delta"] = round(right[key] - left[key], 4)


def summarize_rows(mode: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    result = {
        "mode": mode,
        "total": total,
        "retrieval_hit_rate": round(sum(1 for row in rows if row["retrieval_hit"]) / max(total, 1), 4),
        "source_hit_rate": round(sum(1 for row in rows if row["source_hit"]) / max(total, 1), 4),
        "keyword_hit_rate": round(sum(1 for row in rows if row["keyword_hit"]) / max(total, 1), 4),
        "mrr": round(statistics.mean(row["reciprocal_rank"] for row in rows), 4) if rows else 0.0,
        "avg_latency_sec": round(statistics.mean(row["latency_sec"] for row in rows), 4) if rows else 0.0,
        "avg_retrieved_count": round(statistics.mean(row["retrieved_count"] for row in rows), 4) if rows else 0.0,
        "vector_contribution_rate": round(sum(1 for row in rows if row["vector_in_final"]) / max(total, 1), 4),
        "fallback_usage_rate": round(sum(1 for row in rows if row["fallback_in_final"]) / max(total, 1), 4),
        "rewrite_changed_rate": round(
            sum(1 for row in rows if row["rewritten_query"] and row["rewritten_query"] != row["question"]) / max(total, 1),
            4,
        ),
    }
    if rows:
        for k in RANK_KS:
            pk = f"pr@{k}"; rk = f"recall@{k}"; nk = f"ndcg@{k}"
            if pk in rows[0]:
                result[f"precision@{k}"] = round(statistics.mean(row[pk] for row in rows), 4)
                result[f"recall@{k}"] = round(statistics.mean(row[rk] for row in rows), 4)
                result[f"ndcg@{k}"] = round(statistics.mean(row[nk] for row in rows), 4)
    return result


def summarize_by_category(mode: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["category"], []).append(row)
    return {
        category: summarize_rows(mode, items)
        for category, items in sorted(grouped.items(), key=lambda item: item[0])
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"\n=== {summary['mode'].upper()} ===")
    print(f"total: {summary['total']}")
    print(f"retrieval_hit_rate: {summary['retrieval_hit_rate']:.2%}")
    print(f"source_hit_rate: {summary['source_hit_rate']:.2%}")
    print(f"keyword_hit_rate: {summary['keyword_hit_rate']:.2%}")
    print(f"mrr: {summary['mrr']:.4f}")
    print(f"avg_latency_sec: {summary['avg_latency_sec']}")
    print(f"avg_retrieved_count: {summary['avg_retrieved_count']}")
    print(f"vector_contribution_rate: {summary['vector_contribution_rate']:.2%}")
    print(f"fallback_usage_rate: {summary['fallback_usage_rate']:.2%}")
    print(f"rewrite_changed_rate: {summary['rewrite_changed_rate']:.2%}")
    for k in RANK_KS:
        pk = f"precision@{k}"
        if pk in summary:
            print(f"precision@{k}: {summary[pk]:.2%}")
            print(f"recall@{k}: {summary[f'recall@{k}']:.2%}")
            print(f"ndcg@{k}: {summary[f'ndcg@{k}']:.4f}")


def print_category_breakdown(mode: str, categories: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n=== {mode.upper()} BY CATEGORY ===")
    for category, summary in categories.items():
        print(
            f"{category}: total={summary['total']} "
            f"retrieval_hit_rate={summary['retrieval_hit_rate']:.2%} "
            f"keyword_hit_rate={summary['keyword_hit_rate']:.2%} "
            f"mrr={summary['mrr']:.4f} "
            f"avg_latency_sec={summary['avg_latency_sec']} "
            f"vector_contribution_rate={summary['vector_contribution_rate']:.2%} "
            f"rewrite_changed_rate={summary['rewrite_changed_rate']:.2%}"
        )


def print_comparison(name: str, delta: Dict[str, float]) -> None:
    print(f"\n=== {name} ===")
    for key, value in delta.items():
        if "rate" in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval pipeline gains for Local Mind.")
    parser.add_argument("--dataset", default="test/eval_dataset.json", help="Path to evaluation dataset JSON file.")
    parser.add_argument("--top-k", type=int, default=4, help="Final number of retrieved chunks per query.")
    parser.add_argument("--output", help="Optional output JSON path.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve() if Path(args.dataset).is_absolute() else (PROJECT_DIR / args.dataset).resolve()
    dataset = load_dataset(dataset_path)

    app_module = load_app()
    notes = app_module.load_notes()
    bm25, bm25_chunks = app_module.build_bm25_index(notes)
    vdb = app_module.load_vector_db()

    print("\n=== ENVIRONMENT ===")
    print(f"notes: {len(notes)}")
    print(f"chunks: {len(bm25_chunks)}")
    print(f"bm25_available: {bm25 is not None}")
    print(f"vector_db_available: {vdb is not None}")
    print(f"chat_model_available: {getattr(app_module, 'CHAT_MODEL', None) is not None}")

    bm25_only = evaluate_mode("bm25_only", dataset, vdb, bm25, bm25_chunks, args.top_k)
    hybrid_no_rewrite = evaluate_mode("hybrid_no_rewrite", dataset, vdb, bm25, bm25_chunks, args.top_k)
    pipeline = evaluate_mode("pipeline", dataset, vdb, bm25, bm25_chunks, args.top_k)
    bm25_by_category = summarize_by_category("bm25_only", bm25_only["details"])
    hybrid_by_category = summarize_by_category("hybrid_no_rewrite", hybrid_no_rewrite["details"])
    pipeline_by_category = summarize_by_category("pipeline", pipeline["details"])

    print_summary(bm25_only)
    print_summary(hybrid_no_rewrite)
    print_summary(pipeline)
    print_category_breakdown("bm25_only", bm25_by_category)
    print_category_breakdown("hybrid_no_rewrite", hybrid_by_category)
    print_category_breakdown("pipeline", pipeline_by_category)

    comparisons = {
        "HYBRID_NO_REWRITE vs BM25_ONLY": summarize_delta(bm25_only, hybrid_no_rewrite),
        "PIPELINE vs BM25_ONLY": summarize_delta(bm25_only, pipeline),
        "PIPELINE vs HYBRID_NO_REWRITE": summarize_delta(hybrid_no_rewrite, pipeline),
    }
    for name, delta in comparisons.items():
        print_comparison(name, delta)

    results = {
        "dataset": str(dataset_path),
        "total": len(dataset),
        "environment": {
            "notes": len(notes),
            "chunks": len(bm25_chunks),
            "bm25_available": bm25 is not None,
            "vector_db_available": vdb is not None,
            "chat_model_available": getattr(app_module, "CHAT_MODEL", None) is not None,
        },
        "modes": {
            "bm25_only": bm25_only,
            "hybrid_no_rewrite": hybrid_no_rewrite,
            "pipeline": pipeline,
        },
        "category_breakdown": {
            "bm25_only": bm25_by_category,
            "hybrid_no_rewrite": hybrid_by_category,
            "pipeline": pipeline_by_category,
        },
        "comparisons": comparisons,
    }

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
