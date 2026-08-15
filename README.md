# Local Mind

> 一个**本地优先**的个人知识系统：对话记忆 + 长期笔记 + 混合检索，构成隐私可控、可离线运行的本地 RAG 问答助手。

Local Mind 基于 `Streamlit + Ollama + LanceDB` 构建，面向个人笔记、学习资料与文档为中心的问答场景。它在经典 RAG 之上，借鉴多 Agent 编排思想做了七项升级：**动态路由、多 Agent 协作、流式输出、答案接地校验、知识缺口闭环、模型可插拔、量化评测**，让本地知识库既"答得准"也"答得稳"。



---

## 目录

- [核心能力](#核心能力)
- [系统架构](#系统架构)
- [工作流程](#工作流程)
  - [1. 多 Agent 协作主循环](#1-多-agent-协作主循环)
  - [2. 动态路由](#2-动态路由)
  - [3. 混合检索管道](#3-混合检索管道)
  - [4. 答案接地校验](#4-答案接地校验)
  - [5. 知识缺口闭环](#5-知识缺口闭环)
  - [6. 模型可插拔](#6-模型可插拔)
  - [7. 端到端一次问答时序](#7-端到端一次问答时序)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [量化评测](#量化评测)
- [项目结构](#项目结构)
- [系统展示](#系统展示)
- [注意事项](#注意事项)

---

## 核心能力

Local Mind 把三类互补能力组合成一个实用本地 RAG 系统：

| 能力 | 说明 |
| --- | --- |
| **短期记忆** | 滑动窗口保留最近对话，溢出历史压缩为摘要缓存，跨重启可恢复 |
| **长期知识** | 主动写笔记或导入 `PDF / DOCX / PPTX`，语义分块、本地嵌入、存入向量库 |
| **精确检索** | 查询重写 + BM25 词法 + 向量语义 + 关键词兜底的多阶段混合检索 |
| **动态路由** | 闲聊不检索、知识才检索，省算力又自然（升级①） |
| **多 Agent 协作** | Memory → Router → Knowledge → Response 编排，含充分性判断与步数封顶（升级②） |
| **流式输出** | 回答逐字返回，打字机效果（升级③） |
| **接地校验** | 校验回答是否被召回笔记支撑并给置信度，低置信提示补记（升级④） |
| **知识缺口闭环** | 检索未命中 / 低置信自动记缺口，引导补记形成数据闭环（升级⑤） |
| **模型可插拔** | ollama / openai / mock 三选一，环境变量或侧边栏热切换（升级⑥） |
| **量化评测** | Recall@K / nDCG@K 检索指标 + 端到端回答质量评测（升级⑦） |

---

## 系统架构

![系统整体架构](docs/diagrams/architecture.png)

<details><summary>查看 Mermaid 源码</summary>

```mermaid
flowchart TB
    subgraph UI["① 交互层"]
        U["Streamlit 界面
对话区 + 侧边栏配置"]
    end
    subgraph ORCH["② 编排层 (run_agent_loop, MAX_AGENT_STEPS=8)"]
        MEM["MemoryAgent"]
        ROUTE["RouterAgent"]
        KNOW["KnowledgeAgent"]
        RESP["ResponseAgent"]
        GROUND["GroundingGuardian"]
    end
    subgraph RET["③ 检索层"]
        RW["查询重写"]
        BM25["BM25 词法"]
        VEC["向量检索"]
        FUSE["融合 + 关键词回退"]
    end
    subgraph KB["④ 知识层"]
        NOTES["notes.jsonl 笔记"]
        VDB[("LanceDB 向量索引")]
        DOC["PDF/DOCX/PPTX 摄入"]
    end
    subgraph PROV["⑤ 模型层 (可插拔 ChatProvider)"]
        OLL["OllamaProvider"]
        OAI["OpenAIProvider"]
        MOCK["MockProvider"]
    end

    U --> MEM --> ROUTE
    ROUTE -->|"KNOWLEDGE"| KNOW
    ROUTE -->|"CHAT"| RESP
    KNOW --> RW
    RW --> BM25
    RW --> VEC
    BM25 --> FUSE
    VEC --> FUSE
    FUSE --> KNOW
    KNOW --> RESP
    RESP --> GROUND --> U
    DOC --> NOTES
    DOC --> VDB
    KNOW --> VDB
    RESP --> OLL
    RESP --> OAI
    RESP --> MOCK
    GROUND --> OLL
    GROUND --> OAI
    GROUND --> MOCK

    classDef layerUI fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b;
    classDef layerORCH fill:#cffafe,stroke:#0e7490,color:#083344;
    classDef layerRET fill:#fef3c7,stroke:#b45309,color:#451a03;
    classDef layerKB fill:#dcfce7,stroke:#15803d,color:#052e16;
    classDef layerPROV fill:#f3e8ff,stroke:#7e22ce,color:#3b0764;
    class UI layerUI;
    class ORCH layerORCH;
    class RET layerRET;
    class KB layerKB;
    class PROV layerPROV;
```

</details>


**技术栈**

- **应用层**：Streamlit
- **LLM 服务**：Ollama
- **聊天模型**：`qwen2.5:3b`（默认，轻量、推理快、中文与 JSON 稳定；更强推理可换 `qwen2.5:7b`）
- **嵌入模型**：`embeddinggemma:latest`
- **向量存储**：LanceDB
- **词法检索**：rank-bm25
- **中文分词**：jieba
- **文档解析**：pypdf / python-docx / python-pptx
- **持久化**：JSONL 笔记 + 本地会话缓存

---

## 工作流程

### 1. 多 Agent 协作主循环

`run_agent_loop()` 把一次回答拆成多个 Agent 步骤，按 `MAX_AGENT_STEPS=8` 封顶防止无限循环；各步骤由 `AgentTrace` 记录，便于观察编排过程。

```mermaid
flowchart TD
    IN(["用户输入"]) --> MEM["MemoryAgent\n载入短期记忆 / 摘要"]
    MEM --> R{"RouterAgent\nroute_intent()"}
    R -->|"CHAT 闲聊"| RESP["ResponseAgent\n直接生成（不检索）"]
    R -->|"KNOWLEDGE 知识"| K["KnowledgeAgent\n混合检索 + 充分性判断"]
    K --> SUF{"充分性达标?\nscore / 数量"}
    SUF -->|"否"| SEC["模型复核 → 原查询二次检索 → 合并去重"]
    SEC --> SUF
    SUF -->|"是"| RESP
    RESP --> G{"GroundingGuardian\ngrounded? confidence?"}
    G -->|"低置信 / 未接地"| GAP["写入 gaps.jsonl\n底部 ⚠️ 提示"]
    G -->|"接地通过"| OUT(["流式输出回答"])
    GAP --> OUT
    RESP --> OUT
    OUT --> GUARD{"步数 < MAX_AGENT_STEPS=8 ?"}
    GUARD -->|"否"| END(["结束本轮"])
    GUARD -->|"是"| R
```

### 2. 动态路由

`route_intent()` 先用规则快速预判、再用模型精分，把消息分为 `CHAT`（闲聊）与 `KNOWLEDGE`（知识查询）。闲聊不进知识库检索，直接由模型回应——既省算力又保持对话自然。可在侧边栏「启用意图路由」开关。

```mermaid
flowchart LR
    Q["用户消息"] --> FAST["_fast_route()\n规则快判"]
    FAST -->|"明显闲聊/问候"| CHAT["CHAT\n直接回应"]
    FAST -->|"含疑问词/知识意图"| MODEL["模型分类\nroute_intent()"]
    MODEL --> CHAT
    MODEL --> KNOW["KNOWLEDGE\n进入检索"]
```

### 3. 混合检索管道

`rewrite_query()` 先把口语化问题改写成检索友好形式，再并行跑 BM25 与向量检索，分数归一化融合；质量不足时关键词兜底，KnowledgeAgent 充分性不达标时还会用原查询二次检索并合并去重。

```mermaid
flowchart TD
    Q["用户问题"] --> RW["查询重写\nrewrite_query()"]
    RW --> BM["BM25 词法检索"]
    RW --> VEC["向量检索 (LanceDB)"]
    BM --> F["分数归一化 + 融合"]
    VEC --> F
    F --> D{"检索质量达标?"}
    D -->|"是"| T["Top-K 召回块"]
    D -->|"否"| FB["关键词兜底检索"]
    FB --> T
    T --> SJ{"充分性判断\n_model_sufficiency_judge"}
    SJ -->|"不足"| SEC["原查询二次检索 + 合并去重"]
    SEC --> T
    SJ -->|"充足"| OUT["输出检索上下文"]
```

### 4. 答案接地校验

`grounding_guardian()` 在流式回答生成后，校验回答是否被召回笔记支撑，输出 `grounded`（是否接地）与 `confidence`（0~1）。低置信 / 未接地时在底部给出 ⚠️ 提示并建议补记；无模型时退化为词面重叠启发式。可在侧边栏「启用答案接地校验」开关。


![答案接地校验](docs/diagrams/grounding.png)

<details><summary>查看 Mermaid 源码</summary>

```mermaid
flowchart TD
    A["流式回答生成完成"] --> G{"grounding_guardian()
grounded? confidence?"}
    G -->|"有模型"| M["模型核对
回答 vs 召回笔记"]
    G -->|"无模型"| H["词面重叠启发式"]
    M --> R{"接地通过?
confidence ≥ 阈值"}
    H --> R
    R -->|"是"| OK["标注置信度标签
流式输出"]
    R -->|"否 / 低置信"| GAP["写入 gaps.jsonl
⚠️ 底部提示建议补记"]
    GAP --> OK
```

</details>

### 5. 知识缺口闭环

路由为 `KNOWLEDGE` 但**检索未命中**或**接地低置信**时，写入 `tmp/local_mind/gaps.jsonl`（按 query 去重），对话区给 💡「建议补记」提示，侧边栏「🕳️ 知识缺口」面板列出待补主题并可一键清空——用户补记后回流知识库，形成数据闭环。

```mermaid
flowchart TD
    Q["KNOWLEDGE 查询"] --> R["混合检索"]
    R --> C{"命中? / 接地置信?"}
    C -->|"命中且接地"| OK["正常回答"]
    C -->|"未命中 / 低置信"| GAP["record_knowledge_gap()\n写入 gaps.jsonl"]
    GAP --> TIP["💡 对话区「建议补记」"]
    GAP --> PANEL["🕳️ 侧边栏「知识缺口」列表"]
    PANEL --> ADD["用户补记笔记 / 一键清空"]
    ADD --> KB["更新本地知识库\nnotes.jsonl + 向量索引"]
    KB --> R
```

### 6. 模型可插拔

聊天生成层完全脱离具体框架，抽象为 `ChatProvider`：`OllamaProvider`（本地直连 `/api/chat`）、`OpenAIProvider`（兼容 `/v1/chat/completions` SSE，可接通义/DeepSeek/Claude 等）、`MockProvider`（离线规则引擎，无模型也能跑通全链路，适合 CI / 回归）。`build_provider()` 按 `AI_PROVIDER` 构建，可经环境变量或侧边栏「🤖 模型 Provider」面板热切换。

```mermaid
flowchart TD
    CFG{"AI_PROVIDER\n环境变量 / 侧边栏"} --> B["build_provider()"]
    B --> O["OllamaProvider\n/api/chat 直连流式"]
    B --> OA["OpenAIProvider\n/v1/chat/completions SSE"]
    B --> MK["MockProvider\n离线规则引擎"]
    O --> LOC["本地 Ollama\nqwen2.5:3b"]
    OA --> EXT["兼容端点\n通义 / DeepSeek / Claude"]
    MK --> NONE["无需模型\nCI / 离线演示"]
```

> 本地 Ollama 直连已内置**绕过系统代理**逻辑（`ProxyHandler({})`），避免 Windows 下 urllib 把 `localhost:11434` 误走代理导致连接超时。

### 7. 端到端一次问答时序

一次 KNOWLEDGE 查询的完整调用链：从意图路由、混合检索、充分性复核、流式生成到接地校验，alt 分支展示 CHAT 闲聊的短路路径。

![端到端一次问答时序](docs/diagrams/sequence.png)

<details><summary>查看 Mermaid 源码</summary>

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant UI as Streamlit 界面
    participant MEM as MemoryAgent
    participant RT as RouterAgent
    participant KN as KnowledgeAgent
    participant PR as ChatProvider<br/>(Ollama)
    participant GND as GroundingGuardian
    participant KB as 知识库<br/>(notes + LanceDB)

    U->>UI: 输入问题
    UI->>MEM: 载入短期记忆 + 历史摘要
    MEM-->>UI: 带上下文的对话历史
    UI->>RT: route_intent(消息)
    RT->>PR: 模型分类 CHAT / KNOWLEDGE
    PR-->>RT: 意图标签
    alt 意图 = CHAT（闲聊）
        RT-->>UI: 跳过检索
        UI->>PR: 直接生成回答
    else 意图 = KNOWLEDGE（知识）
        RT->>KN: 进入知识检索
        KN->>KN: 查询重写 rewrite_query()
        KN->>KB: BM25 + 向量并行检索
        KB-->>KN: 候选块
        KN->>PR: 充分性判断 _model_sufficiency_judge
        PR-->>KN: 是否充足
        opt 不充分
            KN->>KB: 原查询二次检索 + 合并去重
            KB-->>KN: 补充块
        end
        KN-->>UI: 检索上下文 + 引用
        UI->>PR: stream_response() 流式生成
        PR-->>UI: token 流（打字机效果）
        UI->>GND: grounding_guardian(问答)
        GND->>KB: 核对召回笔记支撑
        GND-->>UI: grounded + confidence
        opt 低置信 / 未接地
            GND->>KB: 写入 gaps.jsonl
            UI->>U: ⚠️ 建议补记
        end
    end
    UI-->>U: 流式回答 + 置信度标签
```

</details>

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备本地模型

确保 Ollama 已安装并拉取所需模型：

```bash
ollama pull embeddinggemma:latest
ollama pull qwen2.5:3b
```

### 3. 运行应用

```bash
streamlit run local_mind.py
```

打开 Streamlit 显示的浏览器地址，然后：

- 在侧边栏手动添加笔记
- 上传本地 `PDF / DOCX / PPTX` 文件
- 基于本地笔记提问

### 4. 批量导入 `docs/` 下的文档（可选但推荐）

把学习资料放进 `docs/`（支持 `PDF / DOCX / PPTX / MD / TXT`）后，用一行命令一次性抽取、切片、写入知识库（`notes.jsonl` + LanceDB 向量索引），按内容哈希去重，可重复安全运行：

```bash
# 导入 docs/ 与 学习笔记/（默认）
python ingest_docs.py
# 仅导入 docs/
python ingest_docs.py --dirs docs
# 临时无 embedding 模型时，仅写 notes.jsonl、跳过向量库
python ingest_docs.py --no-vector
```

> 导入前请确保 Ollama 在运行（向量化依赖 `embeddinggemma`）。本项目 `docs/` 已内置 30+ 篇 Java 并发 / Redis / MySQL / MQ / JVM / Spring 学习笔记示例。

### Windows 原生运行

若 Python 与 Ollama 装在 Windows（非 WSL），直接在项目目录用终端/PowerShell：

```powershell
py -3 -m pip install -r requirements.txt
ollama pull embeddinggemma:latest
ollama pull qwen2.5:3b
.\run_app_windows.bat
```

如机器上无 `py`，用 `python` 替换 `py -3`。

---

## 配置说明

通过环境变量或侧边栏配置运行参数（侧边栏「🤖 模型 Provider（升级⑥）」可在线切换模型 / 基址 / 密钥并一键应用，无需重启）：

| 变量 | 含义 | 默认值 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | Ollama 服务地址 | `http://localhost:11434` |
| `AI_PROVIDER` | 模型 Provider：`ollama` / `openai` / `mock` | `ollama` |
| `CHAT_MODEL_ID` | 聊天模型名 | `qwen2.5:3b` |
| `AI_API_BASE` | API 基址（openai 模式填兼容端点，如 `https://api.openai.com/v1`） | 回退到 `OLLAMA_BASE_URL` |
| `AI_API_KEY` | openai 模式鉴权密钥（mock 忽略） | 空 |
| `EMBED_MODEL_ID` | 嵌入模型（常量） | `embeddinggemma:latest` |
| `MAX_AGENT_STEPS` | 多 Agent 主循环步数上限（代码常量） | `8` |

侧边栏还提供开关：启用意图路由、启用充分性判断 + 二次检索、启用答案接地校验、启用知识缺口面板。

---

## 量化评测

仓库包含两个评测脚本，覆盖「检索链」与「路由→检索→生成→接地」全链路：

```bash
# 检索层评测（Recall@K / Precision@K / nDCG@K / MRR / 命中率）
python test/retrieval_eval.py --dataset test/eval_dataset.json

# 端到端回答质量评测（路由准确率 / 接地率 / 置信度 / 答案关键词命中率）
python test/answer_quality_eval.py --provider mock --dataset test/eval_dataset.json
```

Windows 原生执行用 `run_eval_windows.bat`。`retrieval_eval.py` 输出 `retrieval_eval_result.json` 与 `full_eval_result.json`；`answer_quality_eval.py` 输出 `answer_quality_result.json`（仅 `--provider mock` 可在无模型环境完整跑通，ollama / openai 需本地已部署模型）。

```mermaid
flowchart LR
    D["eval_dataset.json"] --> R1["retrieval_eval.py"]
    D --> R2["answer_quality_eval.py"]
    R1 --> M1["Recall@K / Precision@K\nnDCG@K / MRR\n命中率 / 延迟"]
    R2 --> M2["路由准确率 / 检索命中率\ngrounded_rate / 平均置信度\n答案关键词命中率"]
```

**支持指标**

- 检索层（`retrieval_eval.py`，仅统计**知识类样本**）：检索命中率、源命中率、`Recall@K`（K∈{1,3,5}，相关集取"来源匹配且命中 ≥50% 关键词"的严格口径）、`Precision@K`、`nDCG@K`、`MRR`、平均延迟、平均检索块、向量贡献率、回退使用率。
- 端到端（`answer_quality_eval.py`）：意图分布 / 路由准确率、检索命中率、接地率 `grounded_rate`、**模型接地率 `model_grounding_rate`（接地校验由模型完成而非启发式回退的比例）**、平均置信度 `avg_confidence`、答案关键词命中率、平均端到端延迟（含路由+检索+生成+接地，模型需预热）。

### 最新评测结果（自动生成）

> 由 `bash tmp/run_eval.sh` 或 `run_eval_windows.bat` 一键填充：先跑 `--provider mock` 离线自检，再跑 `ollama` 真实评测，最后把数字写回本区块。手动运行前为占位。
>


<!-- EVAL_RESULTS_START -->
> 自动生成于 2026-08-14 20:19。检索层取 `pipeline` 模式（混合检索 + 查询重写），K 随 top-k 自动裁剪。

**端到端回答质量（provider=openai）**

| 指标 | 数值 |
| --- | --- |
| 样本数（知识类/总） | 89 / 104 |
| 路由准确率 | 100.00% |
| 检索命中率（知识类） | 97.75% |
| 接地率 grounded_rate（知识类） | 97.75% |
| 模型接地率（非启发式回退） | 94.38% |
| 平均置信度 | 0.9521 |
| 答案关键词命中率 | 93.73% |
| 平均延迟（知识类） | 57.0685 s |
| 意图分布 | KNOWLEDGE:89 / CHAT:15 |

**检索层（mode=pipeline，知识类样本数=89）**

| 指标 | 数值 |
| --- | --- |
| 检索命中率 | 95.51% |
| 源命中率 | 96.63% |
| MRR | 0.8577 |
| Recall@1 | 12.48% |
| Recall@3 | 39.41% |
| nDCG@1 | 0.6854 |
| nDCG@3 | 0.6890 |
| Precision@1 | 68.54% |
| Precision@3 | 67.79% |
| 平均延迟 | 7.6568 s |

<!-- EVAL_RESULTS_END -->

**推荐数据集格式**（`test/eval_dataset.json`）：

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
    "expected_source": "Java并发编程面试题.pdf",
    "expected_intent": "KNOWLEDGE"
  }
]
```

**建议基准方法**：运行三种检索模式比较——`bm25_only`（词法基线）、`hybrid_no_rewrite`（无重写混合）、`pipeline`（重写 + 混合 + 兜底）。

---

## 项目结构

```text
Local_mind/
├── local_mind.py              # 主 Streamlit 应用（记忆 / 路由 / 多 Agent / 检索 / 接地 / Provider）
├── test/
│   ├── retrieval_eval.py      # 检索管道评测（Recall@K / Precision@K / nDCG@K / MRR）
│   ├── answer_quality_eval.py # 端到端回答质量评测
│   ├── compare_direct_vs_bm25.py # 直接 vs BM25 对比
│   └── eval_dataset.json      # 评测数据集
├── requirements.txt           # 项目依赖
├── README.md                  # 项目文档
├── run_app_windows.bat        # Windows 运行应用
├── run_eval_windows.bat       # Windows 运行评测
├── docs/                      # 示例源文档
│   └── diagrams/              # 架构与流程图 PNG + Mermaid 源文件
├── image.png / image-1.png / image-2.png  # 系统展示截图
└── tmp/                       # 运行时数据：notes.jsonl、会话缓存、LanceDB、gaps.jsonl
```

---

## 系统展示

![首页展示](image.png)
![左侧栏详细展示](image1.png)
![文本完整展示](image2.png)

---

## 注意事项

- 检索质量强依赖源文本质量，尤其是存在损坏文本层的 PDF。
- 严重损坏的 PDF 文本可用基于 OCR 的摄入进一步提升分块质量。
- 本地响应速度取决于 Ollama 模型大小、硬件与上下文长度；硬件受限优先选 `qwen2.5:3b`。
- Windows 下若系统启用了 HTTP 代理，本地 Ollama 直连已内置绕过逻辑，无需额外配置。
