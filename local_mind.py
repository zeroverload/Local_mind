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
  ollama pull qwen2.5:3b
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import time
import urllib.request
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
GAPS_JSONL = APP_DIR / "gaps.jsonl"
MEMORY_DIR = APP_DIR / "memory"
SESSION_FILE = MEMORY_DIR / "session.json"
LANCEDB_URI = str(APP_DIR / "lancedb")
TABLE_NOTES = "local_mind_notes"

EMBED_MODEL_ID = "embeddinggemma:latest"
CHAT_MODEL_ID = os.environ.get("CHAT_MODEL_ID", "qwen2.5:3b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# 升级⑥：模型 Provider 可插拔（ollama / openai / mock）
AI_PROVIDER = os.environ.get("AI_PROVIDER", "ollama").lower()   # ollama | openai | mock
AI_API_BASE = os.environ.get("AI_API_BASE", OLLAMA_BASE_URL)     # openai 兼容时填 /v1 上级或完整地址
AI_API_KEY = os.environ.get("AI_API_KEY", "")                   # openai 兼容时填 API Key

# Ollama 单次请求超时（秒）。配合 keep_alive 让模型常驻后，正常调用只需 1~2s；
# 这里给到 120s 兜底（覆盖偶发慢生成），避免像之前 300s 那样卡住太久。可用 OLLAMA_TIMEOUT 覆盖。
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
# 模型常驻时长：避免每条问题都冷启动重新加载（这正是之前评测“卡死/超时”的主因）。
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "5m")
# 接地校验这类“辅助型”调用允许更短超时：小模型常因生成冗长 JSON 而变慢，
# 超时后立即回退到启发式接地（无需模型），不让整轮评测被单次校验拖死。
AUX_TIMEOUT = int(os.environ.get("AUX_TIMEOUT", "30"))

EMBEDDER = OllamaEmbedder(id=EMBED_MODEL_ID, dimensions=768) if OllamaEmbedder else None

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
ENABLE_ROUTER = True  # 升级①：动态路由，CHAT 闲聊跳过检索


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


def record_knowledge_gap(query: str, reason: str, confidence: Optional[float] = None) -> None:
    """知识缺口闭环（升级⑤）：KNOWLEDGE 但检索未命中 / 接地低置信时写入 gaps.jsonl（按 query 去重）。"""
    query = clean_text(query).strip()
    if not query:
        return
    ensure_dirs()
    seen: set = set()
    if GAPS_JSONL.exists():
        for line in GAPS_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line).get("query", ""))
            except Exception:
                continue
    if query in seen:
        return
    record = {"query": query, "reason": reason, "confidence": confidence, "ts": int(time.time())}
    with GAPS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_knowledge_gaps(limit: int = 20) -> List[Dict[str, Any]]:
    """读取知识缺口清单（最近优先）。"""
    if not GAPS_JSONL.exists():
        return []
    gaps: List[Dict[str, Any]] = []
    for line in GAPS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            gaps.append(json.loads(line))
        except Exception:
            continue
    gaps.sort(key=lambda g: g.get("ts", 0), reverse=True)
    return gaps[:limit]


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


# ---------------------------------------------------------------------------
# 文档批量入库：把 docs/（及可选的 学习笔记/）下的 PDF/Word/PPT/MD/TXT
# 抽取、切片、写入 notes.jsonl 与向量库。按内容哈希去重，可重复安全运行。
# ---------------------------------------------------------------------------

def extract_text_from_path(path: Path) -> str:
    """从磁盘文件路径抽取纯文本（支持 PDF / Word / PPT / MD / TXT）。"""
    suffix = (path.suffix or "").lower()
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader

            with open(path, "rb") as fh:
                reader = PdfReader(fh)
                return "\n".join((p.extract_text() or "") for p in reader.pages)
        if suffix == ".docx":
            from docx import Document as DocxDocument

            doc = DocxDocument(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if suffix == ".pptx":
            from pptx import Presentation

            prs = Presentation(str(path))
            texts: List[str] = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        texts.append(shape.text)
            return "\n".join(texts)
        if suffix in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        print(f"[ingest] extract failed {path.name}: {exc}", flush=True)
    return ""


def ingest_file(path: Path, vdb: Optional[Any] = None) -> Optional[Dict[str, Any]]:
    """抽取单个文档并写入知识库（notes.jsonl + 向量库），按内容哈希去重。

    返回写入的 note 字典；若内容已存在或抽取为空，返回 None。
    `source` 统一存为文件名（与现有 notes.jsonl 一致），便于评测按 expected_source 匹配。
    """
    path = Path(path)
    raw = extract_text_from_path(path)
    text = clean_text(raw)
    if not text.strip():
        return None
    h = content_hash(text)
    # 去重：已存在相同内容则跳过
    if NOTES_JSONL.exists():
        for line in NOTES_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("content_hash") == h:
                return None
    note = build_note_record(text, source=path.name, title=path.stem)
    note["content_hash"] = h
    append_note(note)
    if vdb is not None and EMBEDDER is not None:
        insert_note_to_vectordb(vdb, note)
    return note


def ingest_directory(directory: str, vdb: Optional[Any] = None) -> int:
    """批量导入目录下所有文档（递归）。返回新增文档数量。"""
    d = Path(directory)
    if not d.exists():
        return 0
    exts = {".pdf", ".docx", ".pptx", ".txt", ".md"}
    count = 0
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                if ingest_file(p, vdb) is not None:
                    count += 1
                    print(f"  + ingested: {p.name}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! failed: {p.name} ({exc})", flush=True)
    return count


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
    summary = llm_complete(prompt)
    if summary:
        return summary[:SUMMARY_MAX_CHARS]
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
    rewritten = llm_complete(prompt, timeout=AUX_TIMEOUT, max_tokens=64)
    if not rewritten:
        return original
    sanitized = sanitize_rewritten_query(original, rewritten)
    rewrite_cache[cache_key] = sanitized
    if len(rewrite_cache) > 50:
        oldest_key = next(iter(rewrite_cache))
        rewrite_cache.pop(oldest_key, None)
    return sanitized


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

    answer = llm_complete(user_prompt, system=system_prompt)
    if not answer:
        if retrieved:
            answer = "已完成检索，但当前未配置可用对话模型，无法基于召回笔记生成回答。"
        else:
            answer = "本地笔记中未检索到直接相关内容，且当前未配置可用对话模型。"
        update_short_term_memory(session, query, answer)
        return answer, rewritten, retrieved

    update_short_term_memory(session, query, answer)
    return answer, rewritten, retrieved


# ---------------------------------------------------------------------------
# 升级① 动态路由 + 升级③ 流式输出（借鉴 MindBridge 多 Agent 编排）
# 仅在编排层与 UI 层叠加，原有检索/记忆逻辑保持不变。
# ---------------------------------------------------------------------------

GREETING_HINTS = ["你好", "您好", "在吗", "在么", "hi", "hello", "hey", "嗨", "哈喽", "早上好", "晚上好", "下午好"]


def _fast_route(query: str) -> Optional[str]:
    """廉价启发式路由：返回 'CHAT' / 'KNOWLEDGE' / None（不确定需模型判断）。"""
    q = (query or "").strip().lower()
    if not q:
        return "CHAT"
    if len(q) <= 8 and any(hint in q for hint in GREETING_HINTS):
        return "CHAT"
    has_question = bool(
        re.search(r"[？?]|怎么|如何|为什么|什么是|是什么|哪些|区别|步骤|教程|方法|原理|解释|介绍", q)
    )
    if not has_question and len(q) <= 14:
        return "CHAT"
    return None


def route_intent(query: str, session: Dict[str, Any]) -> str:
    """把消息分为 CHAT（闲聊）或 KNOWLEDGE（知识查询）。"""
    fast = _fast_route(query)
    if fast is not None:
        return fast
    prompt = f"""你是本地知识库助手的路由分类器。把用户消息分为两类：
- CHAT：闲聊、打招呼、情绪表达、无明确知识需求的日常对话
- KNOWLEDGE：涉及笔记内容、知识查询、需要检索本地资料才能回答的问题或任务

只输出一个英文单词 CHAT 或 KNOWLEDGE，不要解释。

【历史摘要】
{(session.get("summary") or "(无)").strip()}

【用户消息】
{query}
""".strip()
    label = llm_complete(prompt, timeout=AUX_TIMEOUT, max_tokens=8).upper()
    if "KNOWLEDGE" in label:
        return "KNOWLEDGE"
    if "CHAT" in label:
        return "CHAT"
    return "KNOWLEDGE"


# ---------------------------------------------------------------------------
# 升级⑥：模型 Provider 可插拔抽象层
# 统一入口 llm_complete()（非流式）/ llm_stream()（流式）。
# 支持三种 Provider：
#   - ollama：本地 Ollama HTTP API（默认，零额外依赖）
#   - openai：OpenAI 兼容协议（通义/DeepSeek/Claude 兼容端点等）
#   - mock  ：离线演示模式，无需任何模型即可跑通整条流水线
# ---------------------------------------------------------------------------

class ChatProvider:
    """聊天模型统一抽象。messages 统一为 [{"role":..., "content":...}]。"""
    kind: str = "base"
    model: str = ""

    def complete(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> str:
        raise NotImplementedError

    def stream(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> Iterable[str]:
        for ch in self.complete(messages, timeout=timeout, max_tokens=max_tokens):
            yield ch


# 本地 Ollama 直连：绕过系统/环境变量里的代理。
# Windows 下 urllib 会自动套用系统 HTTP 代理，把 localhost:11434 也走代理导致连接超时；
# 而 curl 通常不走系统代理，所以 curl 秒回、app 却 timed out。这里用空 ProxyHandler 强制直连。
_OLLAMA_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaProvider(ChatProvider):
    kind = "ollama"

    def __init__(self, model: str, base_url: str):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _request(self, messages: List[Dict[str, str]], stream: bool, timeout: Optional[int] = None, max_tokens: Optional[int] = None):
        # keep_alive 让模型在多次调用之间常驻显存/内存，避免每条问题都冷启动重新加载。
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": OLLAMA_KEEP_ALIVE,
        }
        if max_tokens:
            payload["options"] = {"num_predict": max_tokens}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        return _OLLAMA_NO_PROXY.open(req, timeout=timeout if timeout is not None else OLLAMA_TIMEOUT)

    def complete(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> str:
        # 仅在“连接类”错误上重试一次；超时/解析错误直接返回空串，由上层走 fallback，避免长时间阻塞。
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                with self._request(messages, False, timeout=timeout, max_tokens=max_tokens) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                content = (obj.get("message") or {}).get("content", "") or ""
                if attempt == 0:
                    print(f"[ollama] complete({self.model}) in {time.perf_counter() - t0:.1f}s", flush=True)
                return content
            except TimeoutError:
                print(f"[ollama] complete({self.model}) timeout after {time.perf_counter() - t0:.1f}s", flush=True)
                return ""
            except Exception as exc:  # noqa: BLE001
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                print(f"[ollama] complete({self.model}) failed: {exc}", flush=True)
                return ""
        return ""

    def stream(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> Iterable[str]:
        t0 = time.perf_counter()
        with self._request(messages, True, timeout=timeout, max_tokens=max_tokens) as resp:
            for raw in resp:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                delta = (obj.get("message") or {}).get("content", "")
                if delta:
                    yield delta
                if obj.get("done"):
                    break
        print(f"[ollama] stream({self.model}) done in {time.perf_counter() - t0:.1f}s", flush=True)


class OpenAIProvider(ChatProvider):
    kind = "openai"

    def __init__(self, model: str, base_url: str, api_key: str):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _request(self, messages: List[Dict[str, str]], stream: bool, max_tokens: Optional[int] = None):
        url = self.base_url
        if url.endswith("/chat/completions"):
            pass
        elif url.endswith("/v1"):
            url = url.rstrip("/") + "/chat/completions"
        else:
            url = url.rstrip("/") + "/v1/chat/completions"
        payload: Dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return urllib.request.Request(url, data=data, headers=headers)

    def complete(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> str:
        with urllib.request.urlopen(self._request(messages, False, max_tokens=max_tokens), timeout=timeout or 120) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        return (obj.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""

    def stream(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> Iterable[str]:
        with urllib.request.urlopen(self._request(messages, True, max_tokens=max_tokens), timeout=timeout or 120) as resp:
            for raw in resp:
                raw = raw.strip()
                if not raw or not raw.startswith(b"data:"):
                    continue
                payload = raw[len(b"data:"):].strip()
                if payload == b"[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta


def _is_small_talk(text: str) -> bool:
    lowered = (text or "").lower()
    for g in ("你好", "您好", "在吗", "在不在", "hi", "hello", "哈喽", "早", "晚安", "谢谢", "感谢", "在的", "在呀"):
        if g in lowered:
            return True
    if any(w in (text or "") for w in ("？", "?", "怎么", "什么", "为什么", "如何", "哪些", "哪里", "是否")):
        return False
    return len((text or "").strip()) <= 12


def _extract_block(text: str, start: str, end: str = "") -> str:
    try:
        idx = text.index(start)
    except ValueError:
        return ""
    seg = text[idx + len(start):]
    if end:
        try:
            seg = seg[: seg.index(end)]
        except ValueError:
            pass
    return seg.strip()


class MockProvider(ChatProvider):
    """离线演示 Provider：根据消息内容规则化产出，使整条流水线在无模型时也能跑通。"""
    kind = "mock"

    def __init__(self, model: str = "mock"):
        self.model = model

    def complete(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> str:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "") or ""
                break
        # 最终回答场景（build_knowledge_messages / build_chat_messages 产出）
        if "【召回笔记】" in last_user and "充分性判官" not in last_user and "接地校验器" not in last_user:
            notes = _extract_block(last_user, "【召回笔记】")
            notes = [n for n in notes.split("\n") if n.strip() and not n.strip().startswith("[")]
            picked = "\n".join(notes[:2])[:600]
            q = _extract_block(last_user, "【用户问题】", "【改写")
            return (f"（Mock 离线回答）根据本地笔记，关于「{q}」：\n{picked}" if picked
                    else "（Mock 离线回答）本地笔记中未检索到直接相关内容，建议补充更明确的笔记。")
        if "【用户消息】" in last_user and "【对话历史】" in last_user:
            q = _extract_block(last_user, "【用户消息】")
            return f"（Mock 离线回复）你好，这是无模型演示模式下的闲聊回应（你说：{q}）。"
        # 辅助判断场景
        if "路由分类器" in last_user:
            q = _extract_block(last_user, "【用户消息】")
            return "CHAT" if _is_small_talk(q) else "KNOWLEDGE"
        if "充分性判官" in last_user:
            return "SUFFICIENT"
        if "接地校验器" in last_user:
            return '{"grounded": true, "confidence": 0.6, "reason": "Mock 离线模式：默认视为已接地"}'
        if "摘要" in last_user:
            tail = last_user[-500:].replace("【", "").replace("】", "")
            return tail.strip()[:SUMMARY_MAX_CHARS]
        if "当前问题" in last_user:
            q = _extract_block(last_user, "【当前问题】")
            return q or last_user[:40]
        return "[Mock 离线回复] 当前为无模型演示模式，以下为基于上下文的占位回答。"

    def stream(self, messages: List[Dict[str, str]], timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> Iterable[str]:
        yield from self.complete(messages, timeout=timeout, max_tokens=max_tokens)


def build_provider(provider: str, model: str, base_url: str, api_key: str = "") -> ChatProvider:
    provider = (provider or "ollama").lower()
    if provider == "openai":
        return OpenAIProvider(model or "gpt-4o-mini", base_url or "https://api.openai.com/v1", api_key)
    if provider == "mock":
        return MockProvider(model or "mock")
    return OllamaProvider(model or "qwen2.5:3b", base_url or OLLAMA_BASE_URL)


# 模块级默认 Provider（评测脚本直接 import 时也可用）
CHAT_PROVIDER: ChatProvider = build_provider(AI_PROVIDER, CHAT_MODEL_ID, AI_API_BASE, AI_API_KEY)
_PROVIDER_OVERRIDE: Optional[ChatProvider] = None


def set_provider(provider: str, model: str, base_url: str, api_key: str = "") -> None:
    """由侧边栏切换时重建当前生效的 Provider。"""
    global _PROVIDER_OVERRIDE
    _PROVIDER_OVERRIDE = build_provider(provider, model, base_url, api_key)


def get_provider() -> ChatProvider:
    return _PROVIDER_OVERRIDE or CHAT_PROVIDER


def llm_complete(prompt: str, system: str = "", timeout: Optional[int] = None, max_tokens: Optional[int] = None) -> str:
    """统一非流式补全。返回字符串；失败/无输出返回空串（调用点据此走 fallback）。"""
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        return get_provider().complete(messages, timeout=timeout, max_tokens=max_tokens).strip()
    except Exception:
        return ""


def llm_stream(messages: Sequence[Any]) -> Iterable[str]:
    """统一流式补全，逐字 yield；接收 dict 或含 role/content 的对象。"""
    norm: List[Dict[str, str]] = []
    for m in messages or []:
        if isinstance(m, dict):
            norm.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        else:
            role = getattr(m, "role", None)
            content = getattr(m, "content", None)
            if role and content is not None:
                norm.append({"role": role, "content": content})
    try:
        yield from get_provider().stream(norm)
    except Exception as exc:
        yield f"模型调用失败：{exc}"


def stream_response(messages: Sequence[Any]):
    """逐字产出模型回复（统一走 Provider 流式接口）。"""
    yield from llm_stream(messages)


def build_chat_messages(query: str, session: Dict[str, Any]) -> List[Any]:
    """CHAT 路径：仅带短期记忆上下文，不检索知识库。"""
    memory_context = get_short_term_context(session)
    system_prompt = (
        "你是一个本地部署的个人知识库助手。当前用户是在闲聊或日常对话，不需要检索知识库。"
        "请自然、友好地回应，必要时结合对话历史保持连贯。"
    )
    lines = [f"{msg['role']}: {msg['content'][:220]}" for msg in memory_context]
    user_text = f"""【对话历史】
{chr(10).join(lines) if lines else "(无)"}

【用户消息】
{query}""".strip()
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]


def build_knowledge_messages(
    query: str,
    session: Dict[str, Any],
    rewritten: str,
    retrieved: Sequence[Dict[str, Any]],
) -> List[Any]:
    """KNOWLEDGE 路径：组装原有多阶段检索后的回答 prompt（逻辑与原 pipeline 一致）。"""
    context_blocks: List[str] = []
    for index, item in enumerate(retrieved, 1):
        source = item.get("source") or "unknown"
        title = item.get("title") or ""
        head = f"[{index}] source={source} score={item['score']:.3f} match={item['match']}"
        if title:
            head += f" title={title}"
        context_blocks.append(f"{head}\n{item['text']}")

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

    memory_context = get_short_term_context(session)
    recent_dialogue = chr(10).join(
        f"{msg['role']}: {msg['content'][:180]}"
        for msg in memory_context[-MAX_RECENT_CONTEXT_MESSAGES * 2 :]
        if msg["role"] != "system"
    )

    user_prompt = f"""
【历史摘要】
{(session.get("summary") or "(无)").strip()}

【最近对话】
{recent_dialogue or "(无)"}

【用户问题】
{query}

【改写后的检索查询】
{rewritten}

【召回笔记】
{notes_context if notes_context else "(无)"}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# 升级② 多 Agent 协作拆分 + 升级④ GroundingGuardian 答案接地校验
# 借鉴 MindBridge 的 Agent loop：Memory → Router → Knowledge(充分性判断+二次检索)
#                         → Response → Grounding；按步骤上限推进，防止无限循环。
# ---------------------------------------------------------------------------

MAX_AGENT_STEPS = 8
SUFFICIENCY_SCORE_THRESHOLD = 0.35  # 最高融合分低于此值视为可能不充分
ENABLE_SUFFICIENCY_CHECK = True     # KnowledgeAgent：充分性判断 + 二次检索
ENABLE_MODEL_SUFFICIENCY = True     # 边界情况用模型复核充分性（默认开）
ENABLE_GROUNDING = True             # GroundingGuardian：答案接地校验


@dataclass
class AgentTrace:
    steps: List[str] = field(default_factory=list)

    def log(self, msg: str) -> None:
        if len(self.steps) < MAX_AGENT_STEPS * 3:
            self.steps.append(msg)


def _retrieve_merged(
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
    original_query: str,
    rewritten_query: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """混合检索 + 关键词兜底，按 (note_id, chunk_id) 去重保留高分。返回 (结果, 候选查询)。"""
    candidates: List[str] = [rewritten_query]
    if rewritten_query != original_query and original_query:
        candidates.append(original_query)

    merged: Dict[str, Dict[str, Any]] = {}
    for candidate in candidates:
        for item in hybrid_retrieve(vdb, bm25, bm25_chunks, candidate, FINAL_TOP_K):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            if key not in merged or item["score"] > merged[key]["score"]:
                merged[key] = item
    if not merged:
        for item in keyword_fallback_retrieve(bm25_chunks, candidates, FINAL_TOP_K):
            key = f"{item.get('note_id')}::{item.get('chunk_id')}::{item.get('text', '')[:60]}"
            merged[key] = item

    return sorted(merged.values(), key=lambda row: row["score"], reverse=True)[:FINAL_TOP_K], candidates


def _assess_sufficiency(query: str, retrieved: Sequence[Dict[str, Any]]) -> Tuple[bool, str]:
    """启发式充分性判断：返回 (是否充分, 原因)。"""
    if not retrieved:
        return False, "未召回任何笔记"
    top_score = max((r.get("score", 0.0) or 0.0) for r in retrieved)
    if top_score < SUFFICIENCY_SCORE_THRESHOLD:
        return False, f"最高融合分 {top_score:.3f} 低于阈值 {SUFFICIENCY_SCORE_THRESHOLD}"
    if len(retrieved) < 2:
        return False, "召回笔记数量偏少"
    return True, "召回笔记分数与数量充足"


def _model_sufficiency_judge(query: str, retrieved: Sequence[Dict[str, Any]]) -> Optional[bool]:
    """用模型判断召回笔记是否足以回答问题（仅在启发式边界触发）。返回 True/False/None。"""
    snippets = "\n".join(
        f"[{i + 1}] {r.get('text', '')[:240]}" for i, r in enumerate(retrieved[:FINAL_TOP_K])
    )
    prompt = (
        "你是检索充分性判官。判断下面的【召回笔记】是否足以回答【用户问题】。\n"
        "只输出一个英文单词：SUFFICIENT（足够）或 INSUFFICIENT（不足），不要解释。\n\n"
        f"【用户问题】\n{query}\n\n【召回笔记】\n{snippets}"
    ).strip()
    label = llm_complete(prompt, timeout=AUX_TIMEOUT, max_tokens=8).upper()
    if "INSUFFICIENT" in label:
        return False
    if "SUFFICIENT" in label:
        return True
    return None


def knowledge_agent(
    query: str,
    session: Dict[str, Any],
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
    trace: "AgentTrace",
    enable_sufficiency: bool = True,
) -> Tuple[str, List[Dict[str, Any]], bool]:
    """KnowledgeAgent：查询重写 + 混合检索；如不充分则二次检索。返回 (改写查询, 召回, 是否二次检索)。"""
    rewritten = rewrite_query(query, session)
    original_query = (query or "").strip()
    retrieved, _ = _retrieve_merged(vdb, bm25, bm25_chunks, original_query, rewritten)

    if not enable_sufficiency:
        return rewritten, retrieved, False

    sufficient, reason = _assess_sufficiency(query, retrieved)
    trace.log(f"KnowledgeAgent 充分性初判: {'充足' if sufficient else '不足'} - {reason}")
    if sufficient:
        return rewritten, retrieved, False

    # 边界情况用模型复核，避免误触发二次检索
    if ENABLE_MODEL_SUFFICIENCY:
        judge = _model_sufficiency_judge(query, retrieved)
        if judge is True:
            trace.log("KnowledgeAgent 模型复核: 判定充足，停止二次检索")
            return rewritten, retrieved, False

    # 二次检索：改用原始查询重新召回并合并去重
    second, _ = _retrieve_merged(vdb, bm25, bm25_chunks, original_query, original_query)
    did_second = bool(second)
    if second:
        combined: Dict[str, Dict[str, Any]] = {}
        for r in retrieved + second:
            key = f"{r.get('note_id')}::{r.get('chunk_id')}::{r.get('text', '')[:60]}"
            if key not in combined or r["score"] > combined[key]["score"]:
                combined[key] = r
        retrieved = sorted(combined.values(), key=lambda x: x["score"], reverse=True)[:FINAL_TOP_K]
        trace.log(f"KnowledgeAgent 二次检索完成，召回块数: {len(retrieved)}")
    return rewritten, retrieved, did_second


def _parse_grounding_json(raw: str) -> Optional[Dict[str, Any]]:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if "\n" in raw:
            raw = raw.split("\n", 1)[1]
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except Exception:
        return None


def _heuristic_grounding(query: str, answer: str, retrieved: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    notes_blob = " ".join(r.get("text", "") for r in retrieved[:FINAL_TOP_K])
    answer_tokens = set(tokenize(answer))
    note_tokens = set(tokenize(notes_blob))
    if not answer_tokens:
        return {"grounded": True, "confidence": 0.5, "reason": "启发式：无可比对文本", "method": "heuristic"}
    overlap = answer_tokens & note_tokens
    ratio = len(overlap) / max(len(answer_tokens), 1)
    conf = max(0.0, min(1.0, 0.3 + 0.7 * ratio))
    return {"grounded": conf >= 0.5, "confidence": conf, "reason": f"启发式：答案与笔记词面重叠率 {ratio:.2f}", "method": "heuristic"}


def grounding_guardian(
    query: str,
    answer: str,
    retrieved: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """GroundingGuardian：校验回答是否被召回笔记支撑，给出置信度。"""
    if not retrieved:
        return {"grounded": False, "confidence": 0.0, "reason": "无召回笔记，回答未基于本地知识库支撑", "method": "empty"}

    notes_text = "\n".join(
        f"[{i + 1}] {r.get('text', '')}" for i, r in enumerate(retrieved[:FINAL_TOP_K])
    )
    prompt = (
        "你是答案接地校验器。判断【回答】中的事实性内容是否由【召回笔记】直接支持。\n"
        '只输出一行 JSON：{"grounded": true/false, "confidence": 0.0-1.0, "reason": "简短说明"}\n\n'
        "规则：\n"
        "- confidence 表示回答可被召回笔记支撑的程度（0=完全无依据，1=完全有依据）\n"
        "- 若回答明确声明未检索到相关内容，或仅为礼貌性回应，grounded 可为 true、confidence 取 0.6\n"
        "- 不要编造依据\n\n"
        f"【用户问题】\n{query}\n\n【召回笔记】\n{notes_text}\n\n【回答】\n{answer}"
    ).strip()
    raw = llm_complete(prompt, timeout=AUX_TIMEOUT, max_tokens=200)
    parsed = _parse_grounding_json(raw) if raw else None
    if parsed is not None:
        try:
            conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        return {
            "grounded": bool(parsed.get("grounded", conf >= 0.5)),
            "confidence": conf,
            "reason": str(parsed.get("reason", ""))[:200],
            "method": "model",
        }
    return _heuristic_grounding(query, answer, retrieved)


def run_agent_loop(
    query: str,
    session: Dict[str, Any],
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
    router_enabled: bool = True,
    enable_sufficiency: bool = ENABLE_SUFFICIENCY_CHECK,
    enable_grounding: bool = ENABLE_GROUNDING,
) -> Dict[str, Any]:
    """多 Agent 协作主循环（参考 MindBridge 的 Agent loop，步数封顶防死循环）。"""
    trace = AgentTrace()
    trace.log("MemoryAgent: 读取短期记忆与摘要")
    get_short_term_context(session)

    trace.log("RouterAgent: 判断意图")
    intent = route_intent(query, session) if router_enabled else "KNOWLEDGE"
    trace.log(f"RouterAgent: 意图 = {intent}")

    if intent == "CHAT":
        messages = build_chat_messages(query, session)
        return {
            "intent": "CHAT", "rewritten": query, "retrieved": [],
            "messages": messages, "direct": None, "trace": trace.steps,
            "second_retrieval": False, "enable_grounding": False,
        }

    trace.log("KnowledgeAgent: 重写 + 混合检索 (+ 充分性判断/二次检索)")
    rewritten, retrieved, did_second = knowledge_agent(
        query, session, vdb, bm25, bm25_chunks, trace, enable_sufficiency
    )

    if not retrieved:
        trace.log("KnowledgeAgent: 未召回任何笔记，走直出提示")
        return {
            "intent": "KNOWLEDGE", "rewritten": rewritten, "retrieved": [],
            "messages": None,
            "direct": "本地笔记中未检索到直接相关内容，请补充更明确的笔记或换一种问法。",
            "trace": trace.steps, "second_retrieval": did_second, "enable_grounding": False,
        }

    trace.log("ResponseAgent: 组装回答 prompt，进入流式生成")
    messages = build_knowledge_messages(query, session, rewritten, retrieved)
    return {
        "intent": "KNOWLEDGE", "rewritten": rewritten, "retrieved": retrieved,
        "messages": messages, "direct": None, "trace": trace.steps,
        "second_retrieval": did_second, "enable_grounding": enable_grounding,
    }


def prepare_response(
    query: str,
    session: Dict[str, Any],
    vdb: Optional[LanceDb],
    bm25: Optional[Any],
    bm25_chunks: Sequence[Dict[str, Any]],
    router_enabled: bool = True,
    enable_sufficiency: bool = ENABLE_SUFFICIENCY_CHECK,
    enable_grounding: bool = ENABLE_GROUNDING,
) -> Dict[str, Any]:
    """先做路由，再决定走 CHAT 还是 KNOWLEDGE 检索链路（多 Agent 协作版）。返回给 UI 的结构。"""
    return run_agent_loop(
        query=query,
        session=session,
        vdb=vdb,
        bm25=bm25,
        bm25_chunks=bm25_chunks,
        router_enabled=router_enabled,
        enable_sufficiency=enable_sufficiency,
        enable_grounding=enable_grounding,
    )


def response_generator(prepared: Dict[str, Any]):
    """供 st.write_stream 使用的生成器。"""
    if prepared.get("direct") is not None:
        yield prepared["direct"]
        return
    yield from stream_response(prepared["messages"])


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

    # 升级⑥：模型 Provider 可插拔配置
    with st.expander("🤖 模型 Provider（升级⑥）", expanded=False):
        provider_options = ["ollama", "openai", "mock"]
        cur = st.session_state.get("provider_choice", AI_PROVIDER)
        provider_choice = st.selectbox(
            "Provider 类型",
            options=provider_options,
            index=provider_options.index(cur) if cur in provider_options else 0,
            help="ollama=本地 Ollama（默认，零依赖）；openai=OpenAI 兼容协议（通义/DeepSeek/Claude 等）；mock=离线演示，无需任何模型。",
        )
        if provider_choice == "ollama":
            model_in = st.text_input("模型名", value=st.session_state.get("provider_model", CHAT_MODEL_ID))
            base_in = st.text_input("Base URL", value=st.session_state.get("provider_base", OLLAMA_BASE_URL))
            key_in = ""
        elif provider_choice == "openai":
            model_in = st.text_input(
                "模型名",
                value=st.session_state.get("provider_model", "gpt-4o-mini"),
                help="如 gpt-4o-mini / qwen-plus / deepseek-chat",
            )
            base_in = st.text_input(
                "Base URL",
                value=st.session_state.get("provider_base", "https://api.openai.com/v1"),
                help="OpenAI 兼容端点，如 https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            key_in = st.text_input("API Key", value=st.session_state.get("provider_key", ""), type="password")
        else:
            model_in = "mock"
            base_in = ""
            key_in = ""
            st.caption("Mock 模式无需模型，整条流水线（路由/检索/回答/接地）以规则化方式演示。")
        if st.button("🔄 应用模型配置", use_container_width=True, key="apply_provider"):
            st.session_state.provider_choice = provider_choice
            st.session_state.provider_model = model_in
            st.session_state.provider_base = base_in
            st.session_state.provider_key = key_in
            set_provider(provider_choice, model_in, base_in, key_in)
            st.toast(f"已切换 Provider：{provider_choice} / {model_in}")

    st.checkbox(
        "启用意图路由（闲聊跳过检索）",
        value=ENABLE_ROUTER,
        key="router_enabled",
        help="开启后，闲聊/打招呼不进入知识库检索，直接由模型回应（升级①）。",
    )
    st.checkbox(
        "启用充分性判断 + 二次检索",
        value=ENABLE_SUFFICIENCY_CHECK,
        key="enable_sufficiency",
        help="KnowledgeAgent 判断召回是否充分，不足时自动用原查询二次检索（升级②）。",
    )
    st.checkbox(
        "启用答案接地校验 (Grounding)",
        value=ENABLE_GROUNDING,
        key="enable_grounding",
        help="回答生成后校验是否被召回笔记支撑并给出置信度（升级④）。",
    )

    if LanceDb is None:
        st.error("未找到 agno 的 LanceDB 适配，向量检索不可用。")
    elif EMBEDDER is None:
        st.error("未找到 OllamaEmbedder，长期记忆无法向量化。")
    else:
        provider = get_provider()
        if provider.kind == "mock":
            st.info("当前模型 Provider：Mock 离线模式（无需本地模型，整条流水线可演示）。")
        else:
            st.success(f"当前模型 Provider：{provider.kind} / {provider.model}")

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

    st.divider()
    st.subheader("🕳️ 知识缺口")
    gaps = load_knowledge_gaps(limit=15)
    if not gaps:
        st.caption("暂无缺口。当检索未命中或回答接地置信低时，这里会记录待补记的主题。")
    else:
        for g in gaps:
            g_ts = time.strftime("%m-%d %H:%M", time.localtime(g.get("ts", 0)))
            st.caption(f"• {g['query']}  _({g.get('reason', '')} · {g_ts})_")
        if st.button("🧹 清空缺口表", use_container_width=True):
            try:
                GAPS_JSONL.unlink(missing_ok=True)
            except Exception:
                pass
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

    router_on = st.session_state.get("router_enabled", ENABLE_ROUTER)
    enable_sufficiency = st.session_state.get("enable_sufficiency", ENABLE_SUFFICIENCY_CHECK)
    enable_grounding = st.session_state.get("enable_grounding", ENABLE_GROUNDING)
    with st.spinner("多 Agent 编排（路由/检索/生成）中..."):
        prepared = prepare_response(
            query=query,
            session=st.session_state.memory_session,
            vdb=vdb,
            bm25=st.session_state.bm25_index,
            bm25_chunks=st.session_state.bm25_chunks,
            router_enabled=router_on,
            enable_sufficiency=enable_sufficiency,
            enable_grounding=enable_grounding,
        )
    intent = prepared["intent"]

    with st.chat_message("assistant"):
        answer = st.write_stream(response_generator(prepared))

    update_short_term_memory(st.session_state.memory_session, query, answer)

    # 升级④ GroundingGuardian：答案接地校验（仅 KNOWLEDGE 且已开启）
    grounding = None
    if intent != "CHAT" and prepared.get("enable_grounding"):
        grounding = grounding_guardian(query, answer, prepared["retrieved"])

    if intent == "CHAT":
        meta = "路由: CHAT（闲聊，跳过检索）"
    else:
        meta = f"路由: KNOWLEDGE | 改写: `{prepared['rewritten']}` | 召回: {len(prepared['retrieved'])}块"
        if prepared.get("second_retrieval"):
            meta += " | 二次检索✓"
        if grounding is not None:
            meta += f" | 接地置信: {grounding['confidence']:.2f}"
            if not grounding["grounded"]:
                meta += " ⚠️"

    st.caption(meta)

    if grounding is not None and not grounding["grounded"]:
        st.caption(
            f"⚠️ 接地校验：{grounding['reason']}。回答可能部分依赖模型自身知识，建议补充相关笔记。"
        )

    # 升级⑤ 知识缺口闭环：检索未命中 / 接地低置信 → 记录缺口并提示补记
    gap_reason = None
    if intent != "CHAT":
        if not prepared["retrieved"]:
            gap_reason = "检索未命中"
        elif grounding is not None and not grounding["grounded"]:
            gap_reason = f"接地低置信 ({grounding['confidence']:.2f})"
        if gap_reason:
            record_knowledge_gap(
                query, gap_reason, confidence=(grounding["confidence"] if grounding else None)
            )

    if gap_reason:
        st.info(
            f"💡 知识缺口已记录：建议补记「{query}」（{gap_reason}）。"
            f"可在左侧「🕳️ 知识缺口」面板查看，或直接到上方「主动录入长期记忆」补充。"
        )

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
- 多 Agent 协作（升级②，借鉴 MindBridge Agent loop）
  - 编排拆为 `MemoryAgent → RouterAgent → KnowledgeAgent → ResponseAgent`，外加 `GroundingGuardian`（升级④）。
  - `run_agent_loop()` 按步骤上限（`MAX_AGENT_STEPS=8`）推进，防止无限循环。
  - `KnowledgeAgent` 在混合检索后做**充分性判断**：分数/数量不足时用模型复核，仍不足则改用**原查询二次检索**并合并去重；可在侧边栏开关。
- 动态路由（升级①）
  - `route_intent()` 先把每条消息分为 `CHAT`（闲聊）与 `KNOWLEDGE`（知识查询）。
  - 闲聊跳过检索，直接生成，节省算力并保持自然对话体验；可在侧边栏开关。
- 答案接地校验（升级④，GroundingGuardian）
  - 流式回答生成后，校验回答是否被召回笔记支撑，输出 `grounded` 与 `confidence`（0~1）。
  - 低置信/未接地时，底部给出 ⚠️ 提示，建议补记相关笔记；无模型时退化为词面重叠启发式。
  - 可在侧边栏开关。
- 知识缺口闭环（升级⑤）
  - 当路由为 `KNOWLEDGE` 但**检索未命中**或**接地低置信**时，把问题记入 `tmp/local_mind/gaps.jsonl`（按 query 去重）。
  - 对话区给出 💡「建议补记」提示；左侧「🕳️ 知识缺口」面板列出待补主题，可一键清空。
  - 把一次性问答沉淀为可补记的知识清单，形成数据闭环。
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
- 流式输出（升级③）
  - 回答通过 `st.write_stream` + Ollama 流式接口逐字返回，呈现打字机效果。
  - 优先走 `ollama` 直连流式，回退 agno `stream` 与非流式兜底。
        """
    )
