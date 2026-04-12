"""
Local Mind
=================
本地部署的个人知识库系统：
- 短期记忆：滑动窗口 + 摘要压缩 + 本地缓存
- 长期记忆：主动录入 + 本地向量化 + 语义召回
- 精准检索：查询重写 + 语义分块 + BM25 + 向量混合检索

推荐依赖：
  pip install streamlit agno>=2.2.10 lancedb pypdf python-docx python-pptx rank-bm25 jieba
  ollama pull embeddinggemma:latest
  ollama pull llama3.2:latest
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import streamlit as st

try:
    import jieba  # type: ignore
except ImportError:
    jieba = None  # type: ignore

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    BM25Okapi = None  # type: ignore
    HAS_BM25 = False

try:
    from agno.document.base import Document
except ImportError:
    try:
        from agno.document import Document
    except ImportError:
        try:
            from agno.models.document import Document
        except ImportError:
            @dataclass
            class Document:
                content: str
                id: str = field(default_factory=lambda: str(uuid.uuid4()))
                meta_data: Dict[str, Any] = field(default_factory=dict)
                name: str = ""
                embedding: Optional[List[float]] = None

try:
    from agno.knowledge.embedder.ollama import OllamaEmbedder
except ImportError:
    try:
        from agno.embedder.ollama import OllamaEmbedder
    except ImportError:
        OllamaEmbedder = None  # type: ignore

try:
    from agno.models.ollama import Ollama
except ImportError:
    try:
        from agno.model.ollama import Ollama
    except ImportError:
        Ollama = None  # type: ignore

try:
    from agno.models.message import Message as AgnoMessage
except ImportError:
    try:
        from agno.model.message import Message as AgnoMessage
    except ImportError:
        try:
            from agno.message import Message as AgnoMessage
        except ImportError:
            @dataclass
            class AgnoMessage:
                role: str
                content: str

try:
    from agno.vectordb.lancedb import LanceDb, SearchType
except ImportError:
    try:
        from agno.vectordb.lance_db.lance_db import LanceDb, SearchType
    except ImportError:
        try:
            from agno.vector_db.lancedb import LanceDb, SearchType
        except ImportError:
            LanceDb = None  # type: ignore

            class SearchType:
                vector = "vector"


APP_DIR = Path(__file__).resolve().parent / "tmp" / "local_mind"
NOTES_JSONL = APP_DIR / "notes.jsonl"
MEMORY_DIR = APP_DIR / "memory"
SESSION_FILE = MEMORY_DIR / "session.json"
LANCEDB_URI = str(APP_DIR / "lancedb")
TABLE_NOTES = "local_mind_notes"

EMBED_MODEL_ID = "embeddinggemma:latest"
CHAT_MODEL_ID = "llama3.2:latest"

EMBEDDER = OllamaEmbedder(id=EMBED_MODEL_ID, dimensions=768) if OllamaEmbedder else None
CHAT_MODEL = Ollama(id=CHAT_MODEL_ID) if Ollama else None

WINDOW_TURNS = 6
SUMMARY_TRIGGER_TURNS = 10
SUMMARY_MAX_CHARS = 1000
VECTOR_TOP_K = 8
BM25_TOP_K = 8
FINAL_TOP_K = 4
CHUNK_SIZE = 650
CHUNK_OVERLAP = 120
MAX_CONTEXT_CHARS = 1800
MAX_RECENT_CONTEXT_MESSAGES = 3
REWRITE_MIN_QUERY_LEN = 14
REWRITE_MAX_TOKENS = 10


def ensure_dirs() -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9\s\n.,!?，。！？:：;；()（）【】《》“”\"'、\-_/+#]", "", text)
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def normalize_extracted_text(text: str) -> str:
    """
    对 PDF/Office 抽取后的碎片化文本做轻量重组。
    目标不是修复 OCR，而是尽量把“被换行打断的句子”重新拼回段落。
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return ""

    lines = [line.strip() for line in raw.split("\n")]
    merged: List[str] = []
    buffer = ""

    def flush_buffer() -> None:
        nonlocal buffer
        if buffer.strip():
            merged.append(buffer.strip())
        buffer = ""

    for line in lines:
        if not line:
            flush_buffer()
            continue

        # 跳过单独的页码
        if re.fullmatch(r"\d{1,3}", line):
            flush_buffer()
            continue

        normalized = re.sub(r"\s+", " ", line).strip()
        if not normalized:
            continue

        is_heading = bool(re.match(r"^(#|第[一二三四五六七八九十0-9]+|[0-9]+\.)", normalized))
        ends_sentence = bool(re.search(r"[。！？.!?：:]$", buffer))

        if not buffer:
            buffer = normalized
            continue

        if is_heading or ends_sentence:
            flush_buffer()
            buffer = normalized
            continue

        if _is_cjk(buffer[-1] + normalized[0]):
            buffer = f"{buffer}{normalized}"
        else:
            buffer = f"{buffer} {normalized}"

    flush_buffer()
    return "\n\n".join(merged)


def _is_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text or "")


def log_retrieval_status(query: str, vec_count: int, bm25_count: int, final_count: int) -> None:
    print(
        f"[retrieval] query={query!r} vector={vec_count} bm25={bm25_count} final={final_count}",
        flush=True,
    )


def tokenize(text: str) -> List[str]:
    value = (text or "").strip()
    if not value:
        return []
    if _is_cjk(value):
        if jieba is not None:
            return [tok.strip() for tok in jieba.lcut(value) if tok.strip()]
        return [ch for ch in value if not ch.isspace()]
    return [tok for tok in re.split(r"[^a-zA-Z0-9_+#./-]+", value.lower()) if tok]


def should_skip_rewrite(query: str) -> bool:
    value = (query or "").strip()
    if not value:
        return True
    tokens = tokenize(value)
    if len(value) <= REWRITE_MIN_QUERY_LEN:
        return True
    if len(tokens) <= 3:
        return True
    if len(tokens) >= REWRITE_MAX_TOKENS:
        return True
    return False


def semantic_chunk(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    raw = clean_text(text)
    if not raw:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    if not paragraphs:
        paragraphs = [raw]

    chunks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size and len(current) + len(paragraph) + 2 <= chunk_size:
            current = f"{current}\n\n{paragraph}".strip() if current else paragraph
            continue

        sentences = re.split(r"(?<=[。！？.!?])", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(current) + len(sentence) + 1 <= chunk_size:
                current = f"{current}\n{sentence}".strip() if current else sentence
                continue
            if current:
                chunks.append(current.strip())
            if len(sentence) <= chunk_size:
                current = sentence
                continue

            start = 0
            while start < len(sentence):
                end = min(start + chunk_size, len(sentence))
                piece = sentence[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(sentence):
                    current = ""
                    break
                start = max(0, end - overlap)
            else:
                current = ""

    if current.strip():
        chunks.append(current.strip())

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    merged: List[str] = []
    previous_tail = ""
    for chunk in chunks:
        if previous_tail:
            merged.append(f"{previous_tail}\n{chunk}".strip())
        else:
            merged.append(chunk)
        previous_tail = chunk[-overlap:]
    return merged


def extract_text(file: Any) -> str:
    name = file.name.lower()
    file.seek(0)

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(file)
        parts = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(parts)

    if name.endswith(".docx"):
        from docx import Document as DocxDocument

        doc = DocxDocument(file)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    if name.endswith(".pptx"):
        from pptx import Presentation

        prs = Presentation(file)
        texts: List[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text)
        return "\n".join(texts)

    return ""


def content_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


@st.cache_resource
def load_vector_db() -> Optional[LanceDb]:
    ensure_dirs()
    if LanceDb is None:
        return None
    return LanceDb(
        table_name=TABLE_NOTES,
        uri=LANCEDB_URI,
        search_type=SearchType.vector,
        embedder=EMBEDDER,
    )


def append_note(note: Dict[str, Any]) -> None:
    ensure_dirs()
    with NOTES_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(note, ensure_ascii=False) + "\n")


def load_notes() -> List[Dict[str, Any]]:
    ensure_dirs()
    if not NOTES_JSONL.exists():
        return []
    notes: List[Dict[str, Any]] = []
    for line in NOTES_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            notes.append(json.loads(line))
        except Exception:
            continue
    return notes


def build_note_record(text: str, source: str, title: str = "") -> Dict[str, Any]:
    note_id = str(uuid.uuid4())
    normalized = clean_text(text)
    chunks = []
    for idx, chunk_text in enumerate(semantic_chunk(normalized)):
        chunks.append(
            {
                "chunk_id": f"{note_id}_{idx}",
                "note_id": note_id,
                "chunk_idx": idx,
                "text": chunk_text,
                "source": source,
                "title": title,
            }
        )
    return {
        "note_id": note_id,
        "title": title,
        "source": source,
        "text": normalized,
        "chunks": chunks,
        "created_at": int(time.time()),
    }


def insert_note_to_vectordb(vdb: Optional[LanceDb], note: Dict[str, Any]) -> int:
    if vdb is None or EMBEDDER is None:
        return 0

    docs = []
    for chunk in note.get("chunks", []):
        text = chunk.get("text", "").strip()
        if not text:
            continue
        doc = Document(
            id=chunk["chunk_id"],
            content=text,
            meta_data={
                "note_id": chunk["note_id"],
                "chunk_id": chunk["chunk_id"],
                "chunk_idx": chunk["chunk_idx"],
                "source": chunk["source"],
                "title": chunk.get("title", ""),
            },
        )
        # Newer agno/lancedb adapters may expect each document to carry an embedding.
        if not hasattr(doc, "embedding") or getattr(doc, "embedding", None) is None:
            try:
                setattr(doc, "embedding", EMBEDDER.get_embedding(text))
            except Exception:
                pass
        docs.append(doc)
    if not docs:
        return 0

    try:
        sig = inspect.signature(vdb.upsert)
        if "content_hash" in sig.parameters:
            vdb.upsert(documents=docs, content_hash=[content_hash(doc.content) for doc in docs])
        else:
            vdb.upsert(documents=docs)
        return len(docs)
    except Exception as exc:
        print(f"[vectordb] upsert failed: {exc}", flush=True)

    try:
        sig = inspect.signature(vdb.insert)
        for doc in docs:
            if "content_hash" in sig.parameters:
                vdb.insert(documents=[doc], content_hash=[content_hash(doc.content)])
            else:
                vdb.insert(documents=[doc])
        return len(docs)
    except Exception as exc:
        print(f"[vectordb] insert failed: {exc}", flush=True)

    try:
        import lancedb

        rows = []
        for doc in docs:
            rows.append(
                {
                    "id": doc.id,
                    "content": doc.content,
                    "vector": EMBEDDER.get_embedding(doc.content),
                    "note_id": doc.meta_data.get("note_id"),
                    "chunk_id": doc.meta_data.get("chunk_id"),
                    "chunk_idx": doc.meta_data.get("chunk_idx"),
                    "source": doc.meta_data.get("source"),
                    "title": doc.meta_data.get("title"),
                }
            )
        db = lancedb.connect(LANCEDB_URI)
        if TABLE_NOTES in db.table_names():
            table = db.open_table(TABLE_NOTES)
            schema_names = set(getattr(getattr(table, "schema", None), "names", []) or [])
            if not schema_names:
                table.add(rows)
            else:
                field_alias = {"content": ["content", "text", "document"]}
                normalized_rows = []
                for row in rows:
                    normalized: Dict[str, Any] = {}
                    for key, value in row.items():
                        if key in schema_names:
                            normalized[key] = value
                            continue
                        if key in field_alias:
                            target = next((candidate for candidate in field_alias[key] if candidate in schema_names), None)
                            if target is not None:
                                normalized[target] = value
                    if normalized:
                        normalized_rows.append(normalized)
                if not normalized_rows:
                    raise ValueError(f"no compatible fields with existing schema: {sorted(schema_names)}")
                table.add(normalized_rows)
        else:
            db.create_table(TABLE_NOTES, data=rows)
        return len(rows)
    except Exception as exc:
        print(f"[vectordb] lancedb fallback failed: {exc}", flush=True)
        return 0


def vector_db_stats() -> Dict[str, Any]:
    stats = {"table_exists": False, "row_count": 0, "error": ""}
    try:
        import lancedb

        db = lancedb.connect(LANCEDB_URI)
        table_names = set(db.table_names())
        if TABLE_NOTES not in table_names:
            return stats
        stats["table_exists"] = True
        table = db.open_table(TABLE_NOTES)

        # Compatible row-count probing across lancedb versions.
        for attr in ("count_rows", "count"):
            if hasattr(table, attr):
                candidate = getattr(table, attr)
                count = int(candidate() if callable(candidate) else candidate)
                stats["row_count"] = max(0, count)
                return stats

        if hasattr(table, "to_pandas"):
            stats["row_count"] = len(table.to_pandas())
            return stats
        if hasattr(table, "to_arrow"):
            stats["row_count"] = table.to_arrow().num_rows
            return stats
    except Exception as exc:
        stats["error"] = str(exc)
    return stats


def rebuild_vector_index_from_notes(vdb: Optional[LanceDb], notes: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    inserted_total = 0
    failed_notes = 0
    for note in notes:
        inserted = insert_note_to_vectordb(vdb, note)
        if inserted <= 0 and note.get("chunks"):
            failed_notes += 1
        inserted_total += max(inserted, 0)
    return inserted_total, failed_notes


def reset_vector_table() -> Optional[str]:
    try:
        import lancedb

        db = lancedb.connect(LANCEDB_URI)
        if TABLE_NOTES in db.table_names():
            try:
                db.drop_table(TABLE_NOTES)
            except TypeError:
                db.drop_table(TABLE_NOTES, ignore_missing=True)
        return None
    except Exception as exc:
        return str(exc)


def build_bm25_index(notes: Sequence[Dict[str, Any]]) -> Tuple[Optional[Any], List[Dict[str, Any]]]:
    chunks: List[Dict[str, Any]] = []
    for note in notes:
        for chunk in note.get("chunks", []):
            if chunk.get("text", "").strip():
                chunks.append(chunk)
    if not chunks or not HAS_BM25:
        return None, chunks
    corpus = [tokenize(chunk.get("text", "")) for chunk in chunks]
    return BM25Okapi(corpus), chunks


def _vector_search_direct_lancedb(query: str, top_k: int = VECTOR_TOP_K) -> List[Dict[str, Any]]:
    """Direct LanceDB vector search fallback to avoid adapter incompatibilities."""
    if not query.strip() or EMBEDDER is None:
        return []
    try:
        import lancedb

        db = lancedb.connect(LANCEDB_URI)
        if TABLE_NOTES not in db.table_names():
            return []
        table = db.open_table(TABLE_NOTES)
        query_vec = EMBEDDER.get_embedding(query)
        rows = table.search(query_vec).limit(top_k).to_list()
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    for row in rows or []:
        text = row.get("content") or row.get("text") or row.get("document") or ""
        distance = float(row.get("_distance", 0.0) or 0.0)
        score = 1.0 / (1.0 + max(distance, 0.0))
        results.append(
            {
                "text": text,
                "note_id": row.get("note_id"),
                "chunk_id": row.get("chunk_id"),
                "source": row.get("source"),
                "title": row.get("title", ""),
                "score_vec": score,
                "score_bm25": 0.0,
                "modes": {"vector"},
            }
        )
    return results


def vector_search(vdb: Optional[LanceDb], query: str, top_k: int = VECTOR_TOP_K) -> List[Dict[str, Any]]:
    if vdb is None or not query.strip():
        return []

    # Prefer direct LanceDB path first to avoid adapter version differences and noisy logs.
    direct_results = _vector_search_direct_lancedb(query, top_k)
    if direct_results:
        return direct_results

    try:
        docs = vdb.search(query=query, limit=top_k)
    except TypeError:
        try:
            docs = vdb.search(query, limit=top_k)
        except Exception:
            return []
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    for item in docs or []:
        meta = getattr(item, "meta_data", {}) or {}
        results.append(
            {
                "text": getattr(item, "content", "") or "",
                "note_id": meta.get("note_id"),
                "chunk_id": meta.get("chunk_id"),
                "source": meta.get("source"),
                "title": meta.get("title", ""),
                "score_vec": float(getattr(item, "score", 0.0) or 0.0),
                "score_bm25": 0.0,
                "modes": {"vector"},
            }
        )
    return results


def bm25_search(
    bm25: Optional[Any],
    chunks: Sequence[Dict[str, Any]],
    query: str,
    top_k: int = BM25_TOP_K,
) -> List[Dict[str, Any]]:
    if bm25 is None or not chunks or not query.strip():
        return []
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
    results: List[Dict[str, Any]] = []
    for idx in ranked_indices:
        if scores[idx] <= 0:
            continue
        chunk = chunks[idx]
        results.append(
            {
                "text": chunk.get("text", ""),
                "note_id": chunk.get("note_id"),
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source"),
                "title": chunk.get("title", ""),
                "score_vec": 0.0,
                "score_bm25": float(scores[idx]),
                "modes": {"bm25"},
            }
        )
    return results


def _normalize_scores(items: List[Dict[str, Any]], field: str) -> None:
    values = [float(item.get(field, 0.0) or 0.0) for item in items]
    if not values:
        return
    min_value, max_value = min(values), max(values)
    if abs(max_value - min_value) < 1e-9:
        for item in items:
            item[field] = 1.0 if max_value > 0 else 0.0
        return
    for item in items:
        item[field] = (float(item.get(field, 0.0) or 0.0) - min_value) / (max_value - min_value)


def hybrid_retrieve(
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
    query: str,
    top_k: int = FINAL_TOP_K,
) -> List[Dict[str, Any]]:
    vec_results = vector_search(vdb, query, VECTOR_TOP_K)
    bm25_results = bm25_search(bm25, bm25_chunks, query, BM25_TOP_K)

    _normalize_scores(vec_results, "score_vec")
    _normalize_scores(bm25_results, "score_bm25")

    fused: Dict[str, Dict[str, Any]] = {}
    for item in vec_results + bm25_results:
        key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
        if key not in fused:
            fused[key] = item
            continue
        fused[key]["score_vec"] = max(fused[key]["score_vec"], item["score_vec"])
        fused[key]["score_bm25"] = max(fused[key]["score_bm25"], item["score_bm25"])
        fused[key]["modes"] = fused[key]["modes"] | item["modes"]

    for item in fused.values():
        item["score"] = 0.62 * item["score_vec"] + 0.38 * item["score_bm25"]
        item["match"] = "+".join(sorted(item["modes"]))

    ranked = sorted(fused.values(), key=lambda row: row["score"], reverse=True)
    final_results = ranked[:top_k]
    log_retrieval_status(query, len(vec_results), len(bm25_results), len(final_results))
    return final_results


def keyword_fallback_retrieve(
    chunks: Sequence[Dict[str, Any]],
    queries: Sequence[str],
    top_k: int = FINAL_TOP_K,
) -> List[Dict[str, Any]]:
    """在 BM25 / 向量都失效时，基于关键词重叠做本地兜底召回。"""
    if not chunks:
        return []

    query_tokens: List[str] = []
    for query in queries:
        query_tokens.extend(tokenize(query))
    query_tokens = [token for token in query_tokens if token]
    if not query_tokens:
        return []

    ranked: List[Dict[str, Any]] = []
    for chunk in chunks:
        text = chunk.get("text", "")
        chunk_tokens = set(tokenize(text))
        overlap = [token for token in query_tokens if token in chunk_tokens]
        if not overlap:
            continue
        score = len(set(overlap)) / max(len(set(query_tokens)), 1)
        ranked.append(
            {
                "text": text,
                "note_id": chunk.get("note_id"),
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source"),
                "title": chunk.get("title", ""),
                "score_vec": 0.0,
                "score_bm25": score,
                "score": score,
                "match": "keyword_fallback",
                "modes": {"keyword_fallback"},
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def load_session_memory() -> Dict[str, Any]:
    ensure_dirs()
    if not SESSION_FILE.exists():
        return {"messages": [], "summary": "", "turn_count": 0}
    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("messages", [])
            data.setdefault("summary", "")
            data.setdefault("turn_count", 0)
            return data
    except Exception:
        pass
    return {"messages": [], "summary": "", "turn_count": 0}


def save_session_memory(session: Dict[str, Any]) -> None:
    ensure_dirs()
    SESSION_FILE.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_messages(messages: Sequence[Dict[str, str]], previous_summary: str) -> str:
    if not messages:
        return previous_summary or ""
    transcript = "\n".join(f"{msg['role']}: {msg['content'][:300]}" for msg in messages)
    prompt = f"""
你是会话记忆整理器。请把旧对话压缩为后续回答可直接使用的摘要，重点保留：
1. 用户关注主题
2. 已确认事实
3. 用户偏好、限制、待办

要求：
- 只输出中文摘要
- 不超过 {SUMMARY_MAX_CHARS} 字
- 不要编造

【已有摘要】
{(previous_summary or '(无)').strip()}

【新增旧对话】
{transcript}
""".strip()
    if CHAT_MODEL is None:
        fallback = (previous_summary + "\n" + transcript).strip()
        return fallback[-SUMMARY_MAX_CHARS:]
    try:
        out = CHAT_MODEL.invoke(
            messages=[AgnoMessage(role="user", content=prompt)],
            assistant_message=AgnoMessage(role="assistant", content=""),
        )
        summary = (getattr(out, "content", "") or "").strip()
        return (summary or previous_summary or "")[:SUMMARY_MAX_CHARS]
    except Exception:
        fallback = (previous_summary + "\n" + transcript).strip()
        return fallback[-SUMMARY_MAX_CHARS:]


def get_short_term_context(session: Dict[str, Any]) -> List[Dict[str, str]]:
    recent_messages = session.get("messages", [])[-WINDOW_TURNS * 2 :]
    summary = (session.get("summary") or "").strip()
    if summary:
        return [{"role": "system", "content": f"[历史摘要]\n{summary}"}] + recent_messages
    return recent_messages


def update_short_term_memory(session: Dict[str, Any], user_text: str, assistant_text: str) -> None:
    session.setdefault("messages", [])
    session.setdefault("summary", "")
    session.setdefault("turn_count", 0)
    session["messages"].append({"role": "user", "content": user_text})
    session["messages"].append({"role": "assistant", "content": assistant_text})
    session["turn_count"] += 1

    if session["turn_count"] >= SUMMARY_TRIGGER_TURNS and len(session["messages"]) > WINDOW_TURNS * 2:
        overflow = session["messages"][: -(WINDOW_TURNS * 2)]
        session["messages"] = session["messages"][-(WINDOW_TURNS * 2) :]
        session["summary"] = summarize_messages(overflow, session.get("summary", ""))
    save_session_memory(session)


def sanitize_rewritten_query(original: str, rewritten: str) -> str:
    candidate = (rewritten or "").strip()
    if not candidate:
        return original

    candidate = candidate.replace("检索查询", "").replace("改写后的", "")
    candidate = re.sub(r"^(查询语句|查询|语句|结果)\s*[:：]\s*", "", candidate)
    candidate = re.sub(r"^[-*0-9.\s]*", "", candidate)
    candidate = candidate.strip("`\"' ：:;；")
    candidate = candidate.splitlines()[0].strip() if candidate else ""

    invalid_values = {
        "",
        "检索语句",
        "查询语句",
        "改写后的检索语句",
        "改写后的检索语句：",
        "检索查询",
    }
    if candidate in invalid_values or len(candidate) < 2:
        return original
    return candidate


def get_rewrite_cache(session: Dict[str, Any]) -> Dict[str, str]:
    cache = session.setdefault("rewrite_cache", {})
    if not isinstance(cache, dict):
        cache = {}
        session["rewrite_cache"] = cache
    return cache


def rewrite_query(query: str, session: Dict[str, Any]) -> str:
    original = (query or "").strip()
    if not original:
        return ""
    if should_skip_rewrite(original):
        return original

    summary = (session.get("summary") or "").strip()
    cache_key = f"{summary[:200]}::{original}"
    rewrite_cache = get_rewrite_cache(session)
    if cache_key in rewrite_cache:
        return rewrite_cache[cache_key]

    short_context = get_short_term_context(session)
    short_context_text = "\n".join(
        f"{msg['role']}: {msg['content'][:220]}"
        for msg in short_context[-MAX_RECENT_CONTEXT_MESSAGES:]
    )
    prompt = f"""
你是本地知识库的检索查询改写器。请把用户问题改写成更适合召回笔记的检索语句。

要求：
- 保留用户原意
- 补全省略的主语、对象、时间线索
- 提取关键词、实体名、术语、同义表达
- 只输出一行改写后的检索语句，不要解释

【会话摘要】
{(session.get("summary") or '(无)').strip()}

【最近对话】
{short_context_text or '(无)'}

【当前问题】
{original}
""".strip()
    if CHAT_MODEL is None:
        return original
    try:
        out = CHAT_MODEL.invoke(
            messages=[AgnoMessage(role="user", content=prompt)],
            assistant_message=AgnoMessage(role="assistant", content=""),
        )
        rewritten = (getattr(out, "content", "") or "").strip()
        sanitized = sanitize_rewritten_query(original, rewritten)
        rewrite_cache[cache_key] = sanitized
        if len(rewrite_cache) > 50:
            oldest_key = next(iter(rewrite_cache))
            rewrite_cache.pop(oldest_key, None)
        return sanitized
    except Exception:
        return original


def answer_with_memory_and_notes(
    query: str,
    session: Dict[str, Any],
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
) -> Tuple[str, str, List[Dict[str, Any]]]:
    rewritten = rewrite_query(query, session)
    query_candidates: List[str] = [rewritten]
    original_query = (query or "").strip()
    if rewritten != original_query and original_query:
        query_candidates.append(original_query)

    merged: Dict[str, Dict[str, Any]] = {}
    for candidate in query_candidates:
        for item in hybrid_retrieve(vdb, bm25, bm25_chunks, candidate, FINAL_TOP_K):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            if key not in merged or item["score"] > merged[key]["score"]:
                merged[key] = item

    if not merged:
        for item in keyword_fallback_retrieve(bm25_chunks, query_candidates, FINAL_TOP_K):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            merged[key] = item

    retrieved = sorted(merged.values(), key=lambda row: row["score"], reverse=True)[:FINAL_TOP_K]

    if not retrieved:
        answer = "本地笔记中未检索到直接相关内容，请补充更明确的笔记或换一种问法。"
        update_short_term_memory(session, query, answer)
        return answer, rewritten, []

    context_blocks = []
    for index, item in enumerate(retrieved, 1):
        source = item.get("source") or "unknown"
        title = item.get("title") or ""
        head = f"[{index}] source={source} score={item['score']:.3f} match={item['match']}"
        if title:
            head += f" title={title}"
        context_blocks.append(f"{head}\n{item['text']}")

    memory_context = get_short_term_context(session)
    system_prompt = """
你是一个本地部署的个人知识库助手，负责结合会话记忆和本地笔记回答问题。

规则：
1. 优先依据【召回笔记】回答
2. 可以利用【历史摘要】和【最近对话】保持上下文连贯
3. 如果笔记没有直接答案，必须明确说明“本地笔记中未检索到直接相关内容”
4. 不要编造事实，不要假装看过未召回的笔记
5. 回答尽量结构化、简洁，可在结尾给出建议补记哪些笔记
""".strip()

    notes_context = chr(10).join(context_blocks[:FINAL_TOP_K])
    if len(notes_context) > MAX_CONTEXT_CHARS:
        notes_context = notes_context[:MAX_CONTEXT_CHARS]

    recent_dialogue = chr(10).join(
        f"{msg['role']}: {msg['content'][:180]}"
        for msg in memory_context[-MAX_RECENT_CONTEXT_MESSAGES * 2 :]
        if msg["role"] != "system"
    )

    user_prompt = f"""
【历史摘要】
{(session.get("summary") or '(无)').strip()}

【最近对话】
{recent_dialogue or '(无)'}

【用户问题】
{query}

【改写后的检索查询】
{rewritten}

【召回笔记】
{notes_context if notes_context else '(无)'}
""".strip()

    if CHAT_MODEL is None:
        if retrieved:
            answer = "已完成检索，但当前未配置可用对话模型，无法基于召回笔记生成回答。"
        else:
            answer = "本地笔记中未检索到直接相关内容，且当前未配置可用对话模型。"
        update_short_term_memory(session, query, answer)
        return answer, rewritten, retrieved

    try:
        out = CHAT_MODEL.invoke(
            messages=[
                AgnoMessage(role="system", content=system_prompt),
                AgnoMessage(role="user", content=user_prompt),
            ],
            assistant_message=AgnoMessage(role="assistant", content=""),
        )
        answer = (getattr(out, "content", "") or "").strip()
    except Exception as exc:
        answer = f"模型调用失败：{exc}"

    update_short_term_memory(session, query, answer)
    return answer, rewritten, retrieved


st.set_page_config(
    page_title="Local Mind",
    page_icon="🧠",
    layout="wide",
)

ensure_dirs()
vdb = load_vector_db()

if "memory_session" not in st.session_state:
    st.session_state.memory_session = load_session_memory()
if "display_chat" not in st.session_state:
    st.session_state.display_chat = []
if "bm25_index" not in st.session_state:
    st.session_state.bm25_index = None
if "bm25_chunks" not in st.session_state:
    st.session_state.bm25_chunks = []
if "needs_rebuild" not in st.session_state:
    st.session_state.needs_rebuild = True

notes = load_notes()
if st.session_state.needs_rebuild:
    st.session_state.bm25_index, st.session_state.bm25_chunks = build_bm25_index(notes)
    st.session_state.needs_rebuild = False

with st.sidebar:
    st.title("⚙️ Local Mind")
    st.caption("本地知识库：会话记忆、主动录入、语义召回、混合检索。")

    if LanceDb is None:
        st.error("未找到 agno 的 LanceDB 适配，向量检索不可用。")
    elif EMBEDDER is None:
        st.error("未找到 OllamaEmbedder，长期记忆无法向量化。")
    elif CHAT_MODEL is None:
        st.warning("未找到 Ollama 对话模型，仅可完成存储与检索，无法生成高质量回答。")

    st.subheader("✍️ 主动录入长期记忆")
    note_title = st.text_input("笔记标题", placeholder="例如：RAG 检索优化复盘")
    note_source = st.text_input("笔记来源", placeholder="例如：个人总结 / 课程笔记 / 文章摘录")
    note_text = st.text_area("笔记内容", height=180, placeholder="输入或粘贴长期保存的笔记内容")

    if st.button("💾 保存到长期记忆", type="primary", use_container_width=True):
        normalized = clean_text(note_text)
        if not normalized:
            st.error("笔记内容为空，无法保存。")
        else:
            note = build_note_record(normalized, note_source.strip() or "manual_note", note_title.strip())
            inserted = insert_note_to_vectordb(vdb, note)
            append_note(note)
            st.session_state.needs_rebuild = True
            if inserted == 0 and vdb is not None:
                st.warning("笔记已写入本地 JSON，但向量入库失败；当前会优先依赖 BM25 / 关键词兜底检索。")
            st.success(f"已保存笔记，共 {len(note['chunks'])} 个分块，向量入库 {inserted} 个。")
            st.rerun()

    st.divider()
    st.subheader("📂 文件导入长期记忆")
    uploaded_files = st.file_uploader(
        "上传 PDF / Word / PPT",
        type=["pdf", "docx", "pptx"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("📥 解析并入库", use_container_width=True):
        inserted_files = 0
        inserted_chunks = 0
        for file in uploaded_files:
            with st.spinner(f"解析 {file.name} ..."):
                text = clean_text(normalize_extracted_text(extract_text(file)))
                if not text:
                    st.warning(f"{file.name} 未提取到有效文本。")
                    continue
                note = build_note_record(text, file.name, file.name)
                inserted = insert_note_to_vectordb(vdb, note)
                append_note(note)
                inserted_files += 1
                inserted_chunks += inserted
        st.session_state.needs_rebuild = True
        st.success(f"完成导入：{inserted_files} 个文件，向量入库 {inserted_chunks} 个文本块。")
        st.rerun()

    st.divider()
    st.subheader("🔎 检索状态")
    total_chunks = sum(len(note.get("chunks", [])) for note in notes)
    vstats = vector_db_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("笔记数", len(notes))
    col2.metric("分块数", total_chunks)
    col3.metric("向量行数", vstats.get("row_count", 0))
    st.caption(f"BM25: {'已启用' if HAS_BM25 else '未安装 rank_bm25'}")
    if vstats.get("error"):
        st.warning(f"向量库状态检查失败：{vstats['error']}")
    elif vstats.get("table_exists") and vstats.get("row_count", 0) == 0:
        st.warning("向量表存在但行数为 0，当前检索会退化为 BM25/关键词兜底。")

    if st.button("🔄 重建 BM25", use_container_width=True):
        st.session_state.needs_rebuild = True
        st.rerun()
    if st.button("🧱 重建向量索引", use_container_width=True):
        with st.spinner("正在根据 notes.jsonl 重建向量索引..."):
            reset_error = reset_vector_table()
            if reset_error:
                st.error(f"清理旧向量表失败：{reset_error}")
                st.stop()
            inserted_total, failed_notes = rebuild_vector_index_from_notes(vdb, notes)
        if failed_notes > 0:
            st.warning(f"重建完成：写入 {inserted_total} 条向量，失败笔记 {failed_notes} 条。")
        else:
            st.success(f"重建完成：写入 {inserted_total} 条向量。")
        st.rerun()

    st.divider()
    st.subheader("🧠 短期记忆")
    session = st.session_state.memory_session
    st.caption(
        f"总轮次: {session.get('turn_count', 0)} | 窗口内: {len(session.get('messages', [])) // 2} 轮"
    )
    st.text_area(
        "历史摘要",
        value=session.get("summary", ""),
        height=180,
        disabled=True,
    )
    if st.button("🗑️ 清空会话记忆", use_container_width=True):
        st.session_state.memory_session = {"messages": [], "summary": "", "turn_count": 0}
        st.session_state.display_chat = []
        save_session_memory(st.session_state.memory_session)
        st.rerun()

st.title("🧠 Local Mind")
st.caption("面向本地部署个人知识库：智能记忆、精准检索、长期笔记复用。")

for message in st.session_state.display_chat:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])

query = st.chat_input("输入问题，系统会结合会话记忆与本地笔记回答")

if query:
    st.session_state.display_chat.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("查询重写、混合检索、生成回答中..."):
            answer, rewritten_query, retrieved_items = answer_with_memory_and_notes(
                query=query,
                session=st.session_state.memory_session,
                vdb=vdb,
                bm25=st.session_state.bm25_index,
                bm25_chunks=st.session_state.bm25_chunks,
            )
        st.markdown(answer)
        meta = f"改写查询: `{rewritten_query}` | 召回块数: {len(retrieved_items)}"
        st.caption(meta)

    st.session_state.display_chat.append(
        {
            "role": "assistant",
            "content": answer,
            "meta": meta,
        }
    )

with st.expander("📖 机制说明"):
    st.markdown(
        """
- 短期记忆
  - 使用 `WINDOW_TURNS` 保存最近多轮完整问答。
  - 超出窗口的旧消息通过 `summarize_messages()` 压缩为摘要。
  - 摘要和窗口消息写入 `tmp/local_mind/memory/session.json` 做本地缓存。
- 长期记忆
  - 支持主动录入与文件导入。
  - 文本经 `semantic_chunk()` 做语义分块，再写入本地 `LanceDB`。
  - 每个分块保存 `note_id / chunk_id / source / title`，用于语义召回与来源追踪。
- 精准检索
  - `rewrite_query()` 结合会话摘要与最近对话重写问题。
  - `hybrid_retrieve()` 同时执行 BM25 和向量检索，并归一化融合排序。
  - 最终回答同时参考召回笔记和短期记忆，保证连贯性与可解释性。
        """
    )
