# Local Mind

> 一个本地优先的个人知识系统，结合对话记忆、长期笔记存储和混合检索，用于私有的RAG式问答。

Local Mind 是一个围绕 `Streamlit + Ollama + LanceDB` 构建的本地部署知识库应用。它专为个人笔记、学习资料和文档为中心问答场景设计，其中隐私、可控性和离线可用性很重要。

该项目集成了三种互补能力：

- **短期记忆**：滑动窗口、对话摘要和本地缓存持久化
- **长期记忆**：主动笔记摄入、语义分块、本地向量化、语义召回
- **精确检索**：查询重写、BM25 + 向量混合搜索、关键词回退检索

这些组件共同形成了一个实用的本地RAG系统，用于笔记管理、上下文对话和知识重用。

---

## 核心能力

### 1. 对话记忆

应用在**滑动上下文窗口**中保留最近的对话轮次，并将较旧的对话压缩成**持久摘要缓存**。这在多轮交互中保持连续性，同时控制模型输入大小。

- 维护最近轮次以保留短期上下文
- 将溢出历史压缩成紧凑记忆
- 在JSON中本地存储会话记忆，以在重启时恢复

### 2. 长期知识记忆

用户可以主动写笔记或导入文件，如 `PDF / DOCX / PPTX`。导入的内容被规范化、语义分块、本地嵌入并存储在本地向量索引中。

- 主动知识积累的手动笔记摄入
- 多格式文档导入
- 更好的检索粒度的语义分块
- 本地嵌入 + LanceDB存储以进行持久语义搜索

### 3. 混合检索管道

Local Mind 不依赖单一检索策略。它结合词法和语义搜索，以提高对短问题、长尾措辞和部分匹配笔记内容的鲁棒性。

- 检索导向重构的查询重写
- BM25检索以精确关键词敏感性
- 向量检索以语义匹配
- 分数融合和关键词回退以召回稳定性

---

## 架构

```text
用户问题
   |
   v
短期记忆
(窗口 + 摘要 + 缓存)
   |
   v
查询重写
   |
   v
混合检索
(BM25 + 向量 + 回退)
   |
   v
检索上下文压缩
   |
   v
通过Ollama的本地LLM生成
   |
   v
答案 + 记忆更新
```

### 技术栈

- **应用层**：Streamlit
- **LLM服务**：Ollama
- **聊天模型**：`qwen2.5:3b`（默认，轻量、加载/推理快，中文与 JSON 输出稳定；如需更强推理可换 `qwen2.5:7b`，但对你当前硬件更易超时）
- **嵌入模型**：`embeddinggemma:latest`
- **向量存储**：LanceDB
- **词法检索**：rank-bm25
- **中文分词**：jieba
- **文档解析**：pypdf, python-docx, python-pptx
- **持久化**：JSONL笔记 + 本地会话缓存

---

## 检索和记忆设计

### 短期记忆

- 使用可配置滑动窗口保留最近对话
- 将溢出对话压缩成摘要记忆
- 摘要和消息写入：

```text
tmp/local_mind/memory/session.json
```

### 长期记忆

- 笔记存储在：

```text
tmp/local_mind/notes.jsonl
```

- 向量嵌入存储在：

```text
tmp/local_mind/lancedb/
```

### 检索策略

系统使用多阶段检索流程：

1. 将用户问题重写成检索友好的形式
2. 在本地块文本上运行BM25检索
3. 在LanceDB上运行向量检索
4. 规范化并融合分数
5. 如果两个主要检索路径表现不佳，则应用关键词回退
6. 在答案生成前压缩检索证据

这种设计提高了**检索精度**和**系统鲁棒性**在嘈杂笔记或短查询下。

---

## 项目结构

```text
Local_mind/
├── local_mind.py          # 主Streamlit应用
├── test/
│   ├── retrieval_eval.py  # 检索管道评估脚本
│   ├── compare_direct_vs_bm25.py  # 比较直接vs BM25的脚本
│   └── eval_dataset.json  # 检索评估数据集
├── requirements.txt       # 项目依赖
├── README.md              # 项目文档
├── run_app_windows.bat    # Windows运行应用批处理
├── run_eval_windows.bat   # Windows运行评估批处理
├── full_eval_result.json  # 完整评估结果
├── retrieval_eval_result.json  # 检索评估结果
├── docs/                  # 示例源文档
└── tmp/                   # 本地运行时数据、笔记、缓存、向量索引
```

---

## 开始使用

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备本地模型

确保Ollama已安装并可用所需模型：

```bash
ollama pull embeddinggemma:latest
ollama pull qwen2.5:3b
```

### 3. 运行应用

```bash
streamlit run local_mind.py
```

打开Streamlit显示的浏览器URL，然后：

- 在侧边栏手动添加笔记
- 上传本地PDF / DOCX / PPTX文件
- 基于本地笔记提问

### Windows原生运行

如果您的Python和Ollama安装在Windows而不是WSL上，请直接在项目文件夹中使用Windows终端或PowerShell。

1. 安装依赖：

```powershell
py -3 -m pip install -r requirements.txt
```

2. 确保Ollama在Windows上运行并可用所需模型：

```powershell
ollama pull embeddinggemma:latest
ollama pull qwen2.5:3b
```

3. 启动应用：

```powershell
run_app_windows.bat
```

如果你的机器上不可用`py`，请用`python`替换`py -3`。

---

## 评估和量化

此仓库包含两个评估脚本：

```bash
# 检索层评测（Recall@K / Precision@K / nDCG@K / MRR / 命中率）
python test/retrieval_eval.py --dataset test/eval_dataset.json

# 端到端回答质量评测（路由准确率 / 接地率 / 置信度 / 答案关键词命中率）
python test/answer_quality_eval.py --provider mock --dataset test/eval_dataset.json
```

对于Windows原生执行，使用：

```powershell
run_eval_windows.bat
```

`retrieval_eval.py` 将生成：

- `retrieval_eval_result.json`
- `full_eval_result.json`

`answer_quality_eval.py` 将生成 `answer_quality_result.json`（仅 `--provider mock` 可在无模型环境下完整跑通，ollama/openai 需本地已部署模型）。

脚本设计用于量化检索链本身（前者）以及「路由→检索→生成→接地」全链路（后者）。

### 支持的指标

检索层（`retrieval_eval.py`，升级⑦新增排序指标）：

- **检索命中率**：预期笔记内容是否出现在检索块中
- **源命中率**：是否检索到预期源文档
- **Recall@K**：前 K 个结果中覆盖相关块的比例（K ∈ {1, 3, 5}，按 top-k 自动裁剪）
- **Precision@K**：前 K 个结果中相关块的占比
- **nDCG@K**：考虑排名位置的相关度折扣累计增益
- **MRR**：第一个相关检索块的排名质量
- **平均延迟**：每个问题的端到端检索延迟
- **平均检索块**：返回块的平均数量
- **向量贡献率**：向量检索参与最终top-k的频率
- **回退使用率**：需要关键词回退的频率

端到端回答质量（新增 `answer_quality_eval.py`，升级⑦）：

- **意图分布 / 路由准确率**：CHAT 与 KNOWLEDGE 的实际分布，若数据集含 `expected_intent` 则计算路由准确率
- **检索命中率**：路由为 KNOWLEDGE 时，召回块是否含预期笔记
- **接地率 grounded_rate**：接地校验通过（grounded=true）的占比
- **平均置信度 avg_confidence**：接地校验给出的 confidence 均值（0~1）
- **答案关键词命中率**：回答文本对 `expected_keywords` 的覆盖度
- **平均延迟**：单问端到端耗时（秒）

### 推荐数据集格式

创建评估文件如 `test/eval_dataset.json`：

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

### 建议基准方法

运行三种检索模式并比较结果：

- `bm25_only`：词法基线
- `hybrid_no_rewrite`：无重写的BM25 + 向量混合检索
- `pipeline`：查询重写 + 混合检索 + 关键词回退


---

## 系统展示
![首页展示](image.png)
![左侧栏详细展示](image-1.png)
![文本完整展示](image-2.png)


---

## 动态路由、多 Agent 协作与流式输出（升级）

借鉴 MindBridge 的多 Agent 编排思路，Local Mind 已加入七项升级：

- **动态路由（①）**：`route_intent()` 先把每条消息分为 `CHAT`（闲聊）与 `KNOWLEDGE`（知识查询）。闲聊不进入知识库检索，直接由模型回应，既节省算力又保持自然对话。可在侧边栏开关。
- **多 Agent 协作（②）**：编排拆为 `MemoryAgent → RouterAgent → KnowledgeAgent → ResponseAgent`，外加 `GroundingGuardian`（④）。`run_agent_loop()` 按步骤上限（`MAX_AGENT_STEPS=8`）推进，防止无限循环。`KnowledgeAgent` 在混合检索后做**充分性判断**：分数/数量不足时用模型复核，仍不足则改用**原查询二次检索**并合并去重。可在侧边栏开关。
- **答案接地校验（④）**：`grounding_guardian()` 在流式回答生成后校验回答是否被召回笔记支撑，输出 `grounded` 与 `confidence`（0~1）。低置信/未接地时底部给出 ⚠️ 提示并建议补记；无模型时退化为词面重叠启发式。可在侧边栏开关。
- **知识缺口闭环（⑤）**：路由为 `KNOWLEDGE` 但**检索未命中**或**接地低置信**时，把问题写入 `tmp/local_mind/gaps.jsonl`（按 query 去重）；对话区给出 💡「建议补记」提示，左侧「🕳️ 知识缺口」面板列出待补主题并可一键清空，形成数据闭环。
- **流式输出（③）**：回答通过 `st.write_stream` 结合 Ollama 流式接口逐字返回，呈现打字机效果；优先 `ollama` 直连流式，回退 agno `stream` 与非流式兜底。
- **模型可插拔（⑥）**：聊天生成层完全脱离 agno 的 ChatModel，抽象为 `ChatProvider`（`OllamaProvider` / `OpenAIProvider` / `MockProvider`）。可通过环境变量或侧边栏切换：
  - `AI_PROVIDER`：`ollama`（默认）/ `openai` / `mock`
  - `CHAT_MODEL_ID`：聊天模型名（默认 `qwen2.5:3b`；可用 `qwen2.5:7b` 等）
  - `AI_API_BASE`：API 基址（openai 模式填兼容端点，如 `https://api.openai.com/v1`；默认回退到 `OLLAMA_BASE_URL`）
  - `AI_API_KEY`：openai 模式鉴权密钥（mock 模式忽略）
  - 侧边栏「🤖 模型 Provider（升级⑥）」面板可在线选择 provider / 模型 / 基址 / 密钥并一键应用（不重启）。
  - `mock` 模式为离线规则引擎，可在无模型环境下完整演示路由→检索→生成→接地全链路，便于 CI 与回归测试。
- **评测增强（⑦）**：检索评测新增排序类指标 `Recall@K / Precision@K / nDCG@K`（K ∈ {1, 3, 5}）；新增端到端 `answer_quality_eval.py`，量化路由准确率、检索命中率、接地率 grounded_rate、平均置信度、答案关键词命中率与平均延迟，覆盖「路由→检索→生成→接地」完整链路。

至此七项升级（①②③④⑤⑥⑦）全部完成，Local Mind 已具备 MindBridge 级别的多 Agent 编排、流式交互、答案质量保障、模型可插拔与量化评测能力。

---

## 注意事项

- 检索质量强烈依赖源文本质量，尤其是具有损坏文本层的PDF
- 对于严重损坏的PDF文本，基于OCR的摄入可以进一步提高块质量
- 本地响应速度取决于你的Ollama模型大小、硬件和上下文长度
