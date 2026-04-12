from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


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


def evaluate_mode(
    mode: str,
    dataset: Sequence[Dict[str, Any]],
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
    top_k: int,
) -> Dict[str, Any]:
    app_module = load_app()
    rows: List[Dict[str, Any]] = []

    for sample in dataset:
        question = sample["question"]
        expected_keywords = sample.get("expected_keywords", [])
        expected_source = sample.get("expected_source")
        keyword_threshold = float(sample.get("keyword_threshold", 0.5))
        require_source = bool(sample.get("require_source", False))

        start = time.perf_counter()
        if mode == "direct_search":
            retrieved = list(app_module.vector_search(vdb, question, top_k))
        elif mode == "with_bm25_hybrid":
            retrieved = list(app_module.hybrid_retrieve(vdb, bm25, bm25_chunks, question, top_k))
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        latency = time.perf_counter() - start

        retrieval_ok = any(
            is_relevant(item, expected_keywords, expected_source, keyword_threshold, require_source)
            for item in retrieved
        )

        rows.append(
            {
                "question": question,
                "category": sample.get("category", "default"),
                "retrieved_count": len(retrieved),
                "retrieval_hit": retrieval_ok,
                "reciprocal_rank": round(
                    reciprocal_rank(retrieved, expected_keywords, expected_source, keyword_threshold, require_source),
                    4,
                ),
                "latency_sec": round(latency, 4),
                "top_source": retrieved[0].get("source", "") if retrieved else "",
                "top_match": retrieved[0].get("match", "") if retrieved else "",
                "vector_in_final": any("vector" in (item.get("modes") or set()) for item in retrieved),
                "bm25_in_final": any("bm25" in (item.get("modes") or set()) for item in retrieved),
            }
        )

    total = len(rows)
    return {
        "mode": mode,
        "total": total,
        "retrieval_hit_rate": round(sum(1 for row in rows if row["retrieval_hit"]) / max(total, 1), 4),
        "mrr": round(statistics.mean(row["reciprocal_rank"] for row in rows), 4) if rows else 0.0,
        "avg_latency_sec": round(statistics.mean(row["latency_sec"] for row in rows), 4) if rows else 0.0,
        "avg_retrieved_count": round(statistics.mean(row["retrieved_count"] for row in rows), 4) if rows else 0.0,
        "vector_contribution_rate": round(sum(1 for row in rows if row["vector_in_final"]) / max(total, 1), 4),
        "bm25_contribution_rate": round(sum(1 for row in rows if row["bm25_in_final"]) / max(total, 1), 4),
        "details": rows,
    }


def summarize_delta(base: Dict[str, Any], enhanced: Dict[str, Any]) -> Dict[str, float]:
    return {
        "retrieval_hit_rate_delta": round(enhanced["retrieval_hit_rate"] - base["retrieval_hit_rate"], 4),
        "mrr_delta": round(enhanced["mrr"] - base["mrr"], 4),
        "avg_latency_sec_delta": round(enhanced["avg_latency_sec"] - base["avg_latency_sec"], 4),
        "avg_retrieved_count_delta": round(enhanced["avg_retrieved_count"] - base["avg_retrieved_count"], 4),
        "vector_contribution_rate_delta": round(
            enhanced["vector_contribution_rate"] - base["vector_contribution_rate"], 4
        ),
        "bm25_contribution_rate_delta": round(enhanced["bm25_contribution_rate"] - base["bm25_contribution_rate"], 4),
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"\n=== {summary['mode'].upper()} ===")
    print(f"total: {summary['total']}")
    print(f"retrieval_hit_rate: {summary['retrieval_hit_rate']:.2%}")
    print(f"mrr: {summary['mrr']:.4f}")
    print(f"avg_latency_sec: {summary['avg_latency_sec']}")
    print(f"avg_retrieved_count: {summary['avg_retrieved_count']}")
    print(f"vector_contribution_rate: {summary['vector_contribution_rate']:.2%}")
    print(f"bm25_contribution_rate: {summary['bm25_contribution_rate']:.2%}")


def print_delta(delta: Dict[str, float]) -> None:
    print("\n=== WITH_BM25_HYBRID vs DIRECT_SEARCH ===")
    for key, value in delta.items():
        if "rate" in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare direct search vs BM25-enhanced hybrid retrieval.")
    parser.add_argument("--dataset", default="test/eval_dataset.json", help="Path to dataset JSON file.")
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

    direct = evaluate_mode("direct_search", dataset, vdb, bm25, bm25_chunks, args.top_k)
    hybrid = evaluate_mode("with_bm25_hybrid", dataset, vdb, bm25, bm25_chunks, args.top_k)
    delta = summarize_delta(direct, hybrid)

    print_summary(direct)
    print_summary(hybrid)
    print_delta(delta)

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
        "modes": {"direct_search": direct, "with_bm25_hybrid": hybrid},
        "delta": delta,
    }

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
