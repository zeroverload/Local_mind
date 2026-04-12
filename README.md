# Local Mind

> A local-first personal knowledge system that combines conversational memory, long-term note storage, and hybrid retrieval for private RAG-style question answering.

Local Mind is a locally deployed knowledge base application built around `Streamlit + Ollama + LanceDB`. It is designed for personal notes, study materials, and document-centric Q&A scenarios where privacy, controllability, and offline availability matter.

The project integrates three complementary capabilities:

- **Short-term memory**: sliding window, dialogue summarization, and local cache persistence
- **Long-term memory**: proactive note intake, semantic chunking, local vectorization, and semantic recall
- **Precision retrieval**: query rewriting, BM25 + vector hybrid search, and keyword fallback retrieval

Together, these components form a practical local RAG system for note management, contextual conversation, and knowledge reuse.

---

## Core Capabilities

### 1. Conversational Memory

The application keeps recent dialogue turns in a **sliding context window** and compresses older conversation into a **persistent summary cache**. This preserves continuity in multi-turn interactions while keeping model input size under control.

- Maintains recent turns for short-term context retention
- Summarizes overflow history into compact memory
- Stores session memory locally in JSON for recovery across restarts

### 2. Long-Term Knowledge Memory

Users can actively write notes or import files such as `PDF / DOCX / PPTX`. Imported content is normalized, semantically chunked, embedded locally, and stored in a local vector index.

- Manual note intake for proactive knowledge accumulation
- Multi-format document import
- Semantic chunking for better retrieval granularity
- Local embedding + LanceDB storage for persistent semantic search

### 3. Hybrid Retrieval Pipeline

Local Mind does not rely on a single retrieval strategy. It combines lexical and semantic search to improve robustness on short questions, long-tail wording, and partially matched note content.

- Query rewriting for retrieval-oriented reformulation
- BM25 retrieval for exact keyword sensitivity
- Vector retrieval for semantic matching
- Score fusion and keyword fallback for recall stability

---

## Architecture

```text
User Question
   |
   v
Short-Term Memory
(window + summary + cache)
   |
   v
Query Rewriting
   |
   v
Hybrid Retrieval
(BM25 + Vector + Fallback)
   |
   v
Retrieved Context Compression
   |
   v
Local LLM Generation via Ollama
   |
   v
Answer + Memory Update
```

### Technical Stack

- **Application Layer**: Streamlit
- **LLM Serving**: Ollama
- **Chat Model**: `llama3.2:latest`
- **Embedding Model**: `embeddinggemma:latest`
- **Vector Store**: LanceDB
- **Lexical Retrieval**: rank-bm25
- **Chinese Tokenization**: jieba
- **Document Parsing**: pypdf, python-docx, python-pptx
- **Persistence**: JSONL notes + local session cache

---

## Retrieval and Memory Design

### Short-Term Memory

- Recent conversation is preserved using a configurable sliding window
- Overflow dialogue is compressed into summary memory
- Summary and messages are written to:

```text
tmp/local_mind/memory/session.json
```

### Long-Term Memory

- Notes are stored in:

```text
tmp/local_mind/notes.jsonl
```

- Vector embeddings are stored in:

```text
tmp/local_mind/lancedb/
```

### Retrieval Strategy

The system uses a multi-stage retrieval flow:

1. Rewrite the user question into a retrieval-friendly form
2. Run BM25 retrieval over local chunk text
3. Run vector retrieval over LanceDB
4. Normalize and fuse scores
5. Apply keyword fallback if both primary retrieval paths underperform
6. Compress retrieved evidence before answer generation

This design improves both **retrieval precision** and **system robustness** under noisy notes or short queries.

---

## Project Structure

```text
Local_mind/
├── local_mind.py          # Main Streamlit application
├── test/
│   ├── retrieval_eval.py  # Retrieval pipeline evaluation script
│   └── eval_dataset.json  # Retrieval evaluation dataset
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
├── docs/                  # Example source documents
└── tmp/                   # Local runtime data, notes, cache, vector index
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare local models

Make sure Ollama is installed and the required models are available:

```bash
ollama pull embeddinggemma:latest
ollama pull llama3.2:latest
```

### 3. Run the application

```bash
streamlit run local_mind.py
```

Open the browser URL shown by Streamlit, then:

- manually add notes in the sidebar
- upload local PDF / DOCX / PPTX files
- ask questions grounded in your local notes

### Windows Native Run

If your Python and Ollama are installed on Windows instead of WSL, use the Windows terminal or PowerShell directly in the project folder.

1. Install dependencies:

```powershell
py -3 -m pip install -r requirements.txt
```

2. Ensure Ollama is running on Windows and the required models are available:

```powershell
ollama pull embeddinggemma:latest
ollama pull llama3.2:latest
```

3. Start the app:

```powershell
run_app_windows.bat
```

If `py` is unavailable on your machine, replace `py -3` with `python`.

---

## Evaluation and Quantification

This repository includes a retrieval-focused evaluation script:

```bash
python test/retrieval_eval.py --dataset test/eval_dataset.json
```

For Windows native execution, use:

```powershell
run_eval_windows.bat
```

This will generate:

- `retrieval_eval_result.json`

The script is designed to quantify the retrieval chain itself rather than answer generation.

### Supported Metrics

- **Retrieval Hit Rate**: whether the expected note content appears in retrieved chunks
- **Source Hit Rate**: whether the expected source document is retrieved
- **MRR**: ranking quality of the first relevant retrieved chunk
- **Average Latency**: end-to-end retrieval latency per question
- **Average Retrieved Chunks**: average number of returned chunks
- **Vector Contribution Rate**: how often vector retrieval participates in the final top-k
- **Fallback Usage Rate**: how often keyword fallback is needed

### Recommended Dataset Format

Create an evaluation file such as `test/eval_dataset.json`:

```json
[
  {
    "question": "我今天学了什么？",
    "expected_keywords": ["cursor", "API", "角色卡"],
    "expected_source": "manual_note"
  },
  {
    "question": "JMM 主要解决什么问题？",
    "expected_keywords": ["可见性", "原子性", "有序性"],
    "expected_source": "Java并发编程面试题.pdf"
  }
]
```

### Suggested Benchmarking Method

Run three retrieval modes and compare the result:

- `bm25_only`: lexical baseline
- `hybrid_no_rewrite`: BM25 + vector hybrid retrieval without rewrite
- `pipeline`: query rewrite + hybrid retrieval + keyword fallback

This allows you to write quantified results such as:

- retrieval hit rate improved from `62%` to `81%`
- MRR improved from `0.41` to `0.69`
- long-tail / complex query recall improved from `58%` to `79%`

---

## Resume-Oriented Value Proposition

Local Mind is not just a demo UI. It is a complete local RAG engineering exercise that demonstrates:

- memory mechanism design for multi-turn interaction
- hybrid retrieval engineering for knowledge-intensive QA
- local-first AI application deployment
- performance optimization under constrained local inference
- evaluation-driven iteration with measurable outcomes

This makes it suitable as a resume project for roles involving:

- LLM application engineering
- RAG / AI infra prototyping
- AI product backend development
- local/offline intelligent assistant systems

---

## Notes

- Retrieval quality strongly depends on source text quality, especially for PDFs with broken text layers
- For heavily corrupted PDF text, OCR-based ingestion can further improve chunk quality
- Local response speed depends on your Ollama model size, hardware, and context length
