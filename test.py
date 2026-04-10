from __future__ import annotations

import argparse
import copy
import json
import sys
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

app = None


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


def load_app():
    global app
    if app is not None:
        return app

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
    text = text or ""
    matched = sum(1 for keyword in keywords if keyword and keyword in text)
    return matched / max(len(keywords), 1)


def retrieval_hit(
    retrieved: Sequence[Dict[str, Any]],
    expected_keywords: Sequence[str],
    expected_source: Optional[str],
) -> bool:
    if not retrieved:
        return False

    for item in retrieved:
        source = item.get("source") or ""
        text = item.get("text") or ""
        if expected_source and expected_source in source:
            return True
        if keyword_match_ratio(text, expected_keywords) >= 0.5:
            return True
    return False


def answer_hit(answer: str, expected_keywords: Sequence[str]) -> bool:
    return keyword_match_ratio(answer, expected_keywords) >= 0.5


def build_session() -> Dict[str, Any]:
    return {"messages": [], "summary": "", "turn_count": 0, "rewrite_cache": {}}


def baseline_answer(
    question: str,
    retrieved: Sequence[Dict[str, Any]],
) -> str:
    app_module = load_app()
    if not retrieved:
        return "本地笔记中未检索到直接相关内容，请补充更明确的笔记或换一种问法。"

    notes_context = "\n\n".join(
        f"[{idx}] {item.get('text', '')}"
        for idx, item in enumerate(retrieved[: app_module.FINAL_TOP_K], 1)
    )
    if len(notes_context) > app_module.MAX_CONTEXT_CHARS:
        notes_context = notes_context[: app_module.MAX_CONTEXT_CHARS]

    if app_module.CHAT_MODEL is None:
        return "当前未配置可用对话模型。"

    system_prompt = """
你是一个严格依据本地笔记回答问题的助手。
要求：
1. 仅根据提供的召回笔记作答
2. 不要编造
3. 若信息不足，明确说明本地笔记中未检索到直接相关内容
""".strip()

    user_prompt = f"""
【用户问题】
{question}

【召回笔记】
{notes_context}
""".strip()

    try:
        out = app_module.CHAT_MODEL.invoke(
            messages=[
                app_module.AgnoMessage(role="system", content=system_prompt),
                app_module.AgnoMessage(role="user", content=user_prompt),
            ],
            assistant_message=app_module.AgnoMessage(role="assistant", content=""),
        )
        return (getattr(out, "content", "") or "").strip()
    except Exception as exc:
        return f"模型调用失败：{exc}"


def run_baseline(
    question: str,
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
) -> Tuple[str, str, List[Dict[str, Any]]]:
    app_module = load_app()
    retrieved = app_module.hybrid_retrieve(vdb, bm25, bm25_chunks, question, app_module.FINAL_TOP_K)
    if not retrieved:
        retrieved = app_module.keyword_fallback_retrieve(bm25_chunks, [question], app_module.FINAL_TOP_K)
    answer = baseline_answer(question, retrieved)
    return answer, question, list(retrieved)


def run_current(
    question: str,
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
) -> Tuple[str, str, List[Dict[str, Any]]]:
    app_module = load_app()
    session = build_session()
    original_save = getattr(app_module, "save_session_memory", None)
    try:
        if original_save is not None:
            app_module.save_session_memory = lambda session_data: None
        return app_module.answer_with_memory_and_notes(question, session, vdb, bm25, bm25_chunks)
    finally:
        if original_save is not None:
            app_module.save_session_memory = original_save


def evaluate_mode(
    mode: str,
    dataset: Sequence[Dict[str, Any]],
    vdb: Any,
    bm25: Any,
    bm25_chunks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    for sample in dataset:
        question = sample["question"]
        expected_keywords = sample.get("expected_keywords", [])
        expected_source = sample.get("expected_source")

        start = time.perf_counter()
        if mode == "baseline":
            answer, rewritten_query, retrieved = run_baseline(question, vdb, bm25, bm25_chunks)
        else:
            answer, rewritten_query, retrieved = run_current(question, vdb, bm25, bm25_chunks)
        latency = time.perf_counter() - start

        row = {
            "question": question,
            "rewritten_query": rewritten_query,
            "retrieved_count": len(retrieved),
            "retrieval_hit": retrieval_hit(retrieved, expected_keywords, expected_source),
            "answer_hit": answer_hit(answer, expected_keywords),
            "latency_sec": round(latency, 3),
            "answer_preview": answer[:200],
        }
        rows.append(row)

    retrieval_rate = sum(1 for row in rows if row["retrieval_hit"]) / max(len(rows), 1)
    answer_rate = sum(1 for row in rows if row["answer_hit"]) / max(len(rows), 1)
    avg_latency = statistics.mean(row["latency_sec"] for row in rows) if rows else 0.0
    avg_retrieved = statistics.mean(row["retrieved_count"] for row in rows) if rows else 0.0

    return {
        "mode": mode,
        "total": len(rows),
        "retrieval_hit_rate": round(retrieval_rate, 4),
        "answer_hit_rate": round(answer_rate, 4),
        "avg_latency_sec": round(avg_latency, 3),
        "avg_retrieved_count": round(avg_retrieved, 3),
        "details": rows,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"\n=== {summary['mode'].upper()} ===")
    print(f"total: {summary['total']}")
    print(f"retrieval_hit_rate: {summary['retrieval_hit_rate']:.2%}")
    print(f"answer_hit_rate: {summary['answer_hit_rate']:.2%}")
    print(f"avg_latency_sec: {summary['avg_latency_sec']}")
    print(f"avg_retrieved_count: {summary['avg_retrieved_count']}")


def print_comparison(baseline: Dict[str, Any], current: Dict[str, Any]) -> None:
    print("\n=== COMPARISON ===")
    print(
        "retrieval_hit_rate_delta: "
        f"{(current['retrieval_hit_rate'] - baseline['retrieval_hit_rate']):.2%}"
    )
    print(
        "answer_hit_rate_delta: "
        f"{(current['answer_hit_rate'] - baseline['answer_hit_rate']):.2%}"
    )
    print(
        "avg_latency_sec_delta: "
        f"{round(current['avg_latency_sec'] - baseline['avg_latency_sec'], 3)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Local Mind retrieval and answering quality.")
    parser.add_argument("--dataset", required=True, help="Path to evaluation dataset JSON file.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "current", "both"],
        default="both",
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save evaluation results as JSON.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    dataset = load_dataset(dataset_path)

    app_module = load_app()
    notes = app_module.load_notes()
    bm25, bm25_chunks = app_module.build_bm25_index(notes)
    vdb = app_module.load_vector_db()

    results: Dict[str, Any] = {}

    if args.mode in {"baseline", "both"}:
        baseline = evaluate_mode("baseline", dataset, vdb, bm25, bm25_chunks)
        results["baseline"] = baseline
        print_summary(baseline)

    if args.mode in {"current", "both"}:
        current = evaluate_mode("current", dataset, vdb, bm25, bm25_chunks)
        results["current"] = current
        print_summary(current)

    if args.mode == "both":
        print_comparison(results["baseline"], results["current"])

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
