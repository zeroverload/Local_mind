from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


PROJECT_DIR = Path(__file__).resolve().parent
NOTES_JSONL = PROJECT_DIR / "tmp" / "local_mind" / "notes.jsonl"


def load_notes() -> List[Dict[str, Any]]:
    if not NOTES_JSONL.exists():
        raise FileNotFoundError(f"notes file not found: {NOTES_JSONL}")
    notes: List[Dict[str, Any]] = []
    for line in NOTES_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        notes.append(json.loads(line))
    return notes


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dataset file must be a JSON array.")
    return data


def is_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text or "")


def tokenize(text: str) -> List[str]:
    value = (text or "").strip().lower()
    if not value:
        return []
    if is_cjk(value):
        text = re.sub(r"\s+", "", value)
        return [text[i : i + 2] for i in range(max(len(text) - 1, 1))]
    return [tok for tok in re.split(r"[^a-zA-Z0-9_+#./-]+", value) if tok]


def flatten_chunks(notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for note in notes:
        for chunk in note.get("chunks", []):
            chunks.append(chunk)
    return chunks


def lexical_retrieve(chunks: Sequence[Dict[str, Any]], query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scored: List[Tuple[float, Dict[str, Any]]] = []
    query_token_set = set(query_tokens)
    for chunk in chunks:
        text = chunk.get("text", "")
        chunk_tokens = set(tokenize(text))
        overlap = query_token_set & chunk_tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(query_token_set), 1)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "score": round(score, 4),
            "text": chunk.get("text", ""),
            "source": chunk.get("source", ""),
            "chunk_id": chunk.get("chunk_id", ""),
        }
        for score, chunk in scored[:top_k]
    ]


def keyword_match_ratio(text: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return 1.0
    text = text or ""
    matched = sum(1 for keyword in keywords if keyword and keyword in text)
    return matched / max(len(keywords), 1)


def retrieval_hit(
    retrieved: Sequence[Dict[str, Any]],
    expected_keywords: Sequence[str],
    expected_source: str,
) -> bool:
    for item in retrieved:
        if expected_source and expected_source in (item.get("source") or ""):
            return True
        if keyword_match_ratio(item.get("text", ""), expected_keywords) >= 0.5:
            return True
    return False


def build_extractive_answer(retrieved: Sequence[Dict[str, Any]]) -> str:
    if not retrieved:
        return "本地笔记中未检索到直接相关内容，请补充更明确的笔记或换一种问法。"
    return "\n".join(item["text"][:220] for item in retrieved[:2])


def answer_hit(answer: str, expected_keywords: Sequence[str]) -> bool:
    return keyword_match_ratio(answer, expected_keywords) >= 0.5


def evaluate(dataset: Sequence[Dict[str, Any]], chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    details: List[Dict[str, Any]] = []
    for sample in dataset:
        start = time.perf_counter()
        retrieved = lexical_retrieve(chunks, sample["question"])
        answer = build_extractive_answer(retrieved)
        latency = time.perf_counter() - start
        details.append(
            {
                "question": sample["question"],
                "retrieved_count": len(retrieved),
                "retrieval_hit": retrieval_hit(
                    retrieved,
                    sample.get("expected_keywords", []),
                    sample.get("expected_source", ""),
                ),
                "answer_hit": answer_hit(answer, sample.get("expected_keywords", [])),
                "latency_sec": round(latency, 4),
                "top_source": retrieved[0]["source"] if retrieved else "",
                "answer_preview": answer[:180],
            }
        )

    total = len(details)
    return {
        "total": total,
        "retrieval_hit_rate": round(sum(1 for item in details if item["retrieval_hit"]) / max(total, 1), 4),
        "answer_hit_rate": round(sum(1 for item in details if item["answer_hit"]) / max(total, 1), 4),
        "avg_latency_sec": round(statistics.mean(item["latency_sec"] for item in details), 4) if details else 0.0,
        "avg_retrieved_count": round(statistics.mean(item["retrieved_count"] for item in details), 4) if details else 0.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline retrieval evaluation for Local Mind.")
    parser.add_argument("--dataset", default="eval_dataset.json", help="Path to evaluation dataset JSON file.")
    parser.add_argument("--output", help="Optional output JSON path.")
    args = parser.parse_args()

    dataset = load_dataset((PROJECT_DIR / args.dataset).resolve() if not Path(args.dataset).is_absolute() else Path(args.dataset))
    notes = load_notes()
    chunks = flatten_chunks(notes)
    summary = evaluate(dataset, chunks)

    print("\n=== OFFLINE RETRIEVAL EVAL ===")
    print(f"total: {summary['total']}")
    print(f"retrieval_hit_rate: {summary['retrieval_hit_rate']:.2%}")
    print(f"answer_hit_rate: {summary['answer_hit_rate']:.2%}")
    print(f"avg_latency_sec: {summary['avg_latency_sec']}")
    print(f"avg_retrieved_count: {summary['avg_retrieved_count']}")

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
