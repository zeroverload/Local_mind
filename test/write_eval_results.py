"""把评测结果（tmp/retrieval_eval_result.json, tmp/answer_quality_result.json）写回 README 的标记区块。

仅依赖标准库。被 run_eval.sh / run_eval_windows.bat 调用。
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(os.getcwd())
README = ROOT / "README.md"
RET = ROOT / "tmp" / "retrieval_eval_result.json"
AQ = ROOT / "tmp" / "answer_quality_result.json"

START, END = "<!-- EVAL_RESULTS_START -->", "<!-- EVAL_RESULTS_END -->"


def pct(x):
    try:
        return f"{float(x):.2%}"
    except (TypeError, ValueError):
        return "n/a"


def fmt(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def build_block():
    lines = [
        f"> 自动生成于 {datetime.now():%Y-%m-%d %H:%M}。检索层取 `pipeline` 模式（混合检索 + 查询重写），K 随 top-k 自动裁剪。\n"
    ]

    if AQ.exists():
        try:
            aq = json.loads(AQ.read_text(encoding="utf-8"))
        except Exception:
            aq = {}
        s = aq.get("summary", {})
        lines.append(f"**端到端回答质量（provider={aq.get('provider', 'ollama')}）**\n")
        lines.append("| 指标 | 数值 |")
        lines.append("| --- | --- |")
        lines.append(f"| 样本数（知识类/总） | {s.get('knowledge_total', 'n/a')} / {s.get('total', 'n/a')} |")
        lines.append(f"| 路由准确率 | {pct(s.get('routing_accuracy'))} |")
        lines.append(f"| 检索命中率（知识类） | {pct(s.get('retrieval_hit_rate'))} |")
        lines.append(f"| 接地率 grounded_rate（知识类） | {pct(s.get('grounded_rate'))} |")
        if s.get("model_grounding_rate") is not None:
            lines.append(f"| 模型接地率（非启发式回退） | {pct(s.get('model_grounding_rate'))} |")
        lines.append(f"| 平均置信度 | {fmt(s.get('avg_confidence'))} |")
        lines.append(f"| 答案关键词命中率 | {pct(s.get('avg_answer_keyword_hit_rate'))} |")
        lines.append(f"| 平均延迟（知识类） | {fmt(s.get('avg_latency_sec'))} s |")
        idist = s.get("intent_distribution", {})
        if idist:
            lines.append("| 意图分布 | " + " / ".join(f"{k}:{v}" for k, v in idist.items()) + " |")
        lines.append("")
    else:
        lines.append("_（端到端评测未运行：Ollama 可用时执行 `python test/answer_quality_eval.py --provider ollama`）_\n")

    if RET.exists():
        try:
            ret = json.loads(RET.read_text(encoding="utf-8"))
        except Exception:
            ret = {}
        modes = ret.get("modes", {})
        mode_name = "pipeline" if "pipeline" in modes else (next(iter(modes)) if modes else None)
        if mode_name:
            # summarize_rows 的输出本身即含全部指标（retrieval_hit_rate / mrr / recall@k 等），无 summary 嵌套
            ms = modes[mode_name]
            ks = sorted({int(k.split("@")[1]) for k in ms if k.startswith("recall@")})
            lines.append(f"**检索层（mode={mode_name}，知识类样本数={ms.get('total', ret.get('total', 'n/a'))}）**\n")
            lines.append("| 指标 | 数值 |")
            lines.append("| --- | --- |")
            if "retrieval_hit_rate" in ms:
                lines.append(f"| 检索命中率 | {pct(ms.get('retrieval_hit_rate'))} |")
            if "source_hit_rate" in ms:
                lines.append(f"| 源命中率 | {pct(ms.get('source_hit_rate'))} |")
            if "mrr" in ms:
                lines.append(f"| MRR | {fmt(ms.get('mrr'))} |")
            for k in ks:
                lines.append(f"| Recall@{k} | {pct(ms.get(f'recall@{k}'))} |")
            for k in ks:
                lines.append(f"| nDCG@{k} | {fmt(ms.get(f'ndcg@{k}'))} |")
            for k in ks:
                lines.append(f"| Precision@{k} | {pct(ms.get(f'precision@{k}'))} |")
            if "avg_latency_sec" in ms:
                lines.append(f"| 平均延迟 | {fmt(ms.get('avg_latency_sec'))} s |")
            lines.append("")
    else:
        lines.append("_（检索层评测未运行：Ollama 可用时执行 `python test/retrieval_eval.py`）_\n")

    return "\n".join(lines)


def main():
    if not README.exists():
        print("[WARN] 未找到 README.md", file=sys.stderr)
        return 1
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print("[WARN] 未找到 EVAL_RESULTS 标记，跳过写回", file=sys.stderr)
        return 1
    block = build_block()
    pre, _, post = text.partition(START)
    _, _, tail = post.partition(END)
    README.write_text(pre + START + "\n" + block + "\n" + END + tail, encoding="utf-8")
    print("[OK] 已写回 README.md 评测结果区块")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
