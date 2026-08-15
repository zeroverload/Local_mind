"""把评测数据集扩到 ~100 题，并校验每个知识题的关键词确实存在于源文档文本（避免 OCR 缺字导致误判）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 加载已入库笔记，构建 source -> text
notes_by_source = {}
for line in (ROOT / "tmp" / "local_mind" / "notes.jsonl").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        rec = json.loads(line)
    except Exception:
        continue
    notes_by_source.setdefault(rec.get("source", ""), (rec.get("text", "") or ""))

# 现有 32 条知识题（已校验可工作）
existing_knowledge = [
    ("concurrency", "Java并发编程面试题.pdf", [("Java 并发编程面试常考哪些知识点？", ["并发", "线程", "锁", "面试"])]),
    ("concurrency", "第 02 篇：JMM-并发三大问题的根源.pdf", [("JMM 解决了哪三大问题？", ["可见性", "原子性", "有序性"])]),
    ("concurrency", "第 03 篇：synchronized-从无锁到重量级锁.pdf", [("synchronized 的锁升级过程是怎样的？", ["偏向锁", "轻量级锁", "重量级锁"])]),
    ("concurrency", "第 04 篇：volatile-轻量级的可见性保证.pdf", [("volatile 能保证原子性吗？", ["可见性", "原子性", "内存屏障"])]),
    ("concurrency", "第 05 篇：CAS-乐观锁的底层武器.pdf", [("CAS 有什么缺点？ABA 问题怎么解决？", ["ABA", "自旋", "版本号"])]),
    ("concurrency", "第 06 篇：AQS-所有锁的骨架.pdf", [("AQS 的核心思想是什么？", ["AQS", " state", "CLH", "队列"])]),
    ("concurrency", "第 07 篇：ReentrantLock-AQS 的最佳实践.pdf", [("ReentrantLock 和 synchronized 有什么区别？", ["可中断", "公平锁", "Condition"])]),
    ("concurrency", "第 08 篇：线程池-并发的基础设施.pdf", [("线程池的核心参数有哪些？", ["核心线程", "队列", "最大线程", "拒绝策略"])]),
    ("concurrency", "第 09 篇：ThreadLocal-线程的专属抽屉.pdf", [("ThreadLocal 为什么会内存泄漏？", ["ThreadLocal", "弱引用", "内存泄漏"])]),
    ("concurrency", "第 10 篇：分布式锁-从单机到分布式的跨越.pdf", [("如何用 Redis 实现分布式锁？", ["分布式锁", "SETNX", "过期时间"])]),
    ("redis", "第 11 篇：Redis 数据结构-凭什么这么快.pdf", [("Redis 为什么这么快？", ["内存", "单线程", "IO多路复用"])]),
    ("redis", "第 12 篇：Redis 持久化-数据不丢的秘密.pdf", [("Redis 的 RDB 和 AOF 有什么区别？", ["RDB", "AOF", "持久化"])]),
    ("redis", "第 13 篇：缓存三大问题-击穿、穿透、雪崩.pdf", [("缓存穿透、击穿、雪崩分别是什么？怎么解决？", ["穿透", "击穿", "雪崩", "布隆过滤器"])]),
    ("redis", "第 14 篇：缓存一致性-保证不了的真相.pdf", [("如何保证缓存和数据库的一致性？", ["一致性", "延迟双删", "更新"])]),
    ("redis", "第 15 篇：Redis 集群-主从、哨兵、Cluster.pdf", [("Redis 集群有哪几种模式？", ["主从", "哨兵", "Cluster"])]),
    ("mysql", "第 16 篇：MySQL 索引-B+树为什么能这么快.pdf", [("为什么 MySQL 用 B+ 树做索引？", ["B+树", "磁盘", "叶子节点"])]),
    ("mysql", "第 17 篇：MySQL 事务-ACID 背后的代价.pdf", [("事务的 ACID 分别靠什么保证？", ["原子性", "一致性", "隔离性", "持久性"])]),
    ("mysql", "第 18 篇：MVCC-读不加锁的秘密.pdf", [("MVCC 是怎么实现读不加锁的？", ["MVCC", "版本链", "ReadView", "undo log"])]),
    ("mysql", "第 19 篇：MySQL 三大日志-binlog、redo、undo.pdf", [("binlog、redo log、undo log 分别有什么用？", ["binlog", "redo", "undo", "日志"])]),
    ("mysql", "第 20 篇：SQL 执行流程-一条 SQL 的完整旅程.pdf", [("一条 SQL 在 MySQL 里是怎么执行的？", ["连接器", "优化器", "执行器", "存储引擎"])]),
    ("mq", "第 21 篇：消息可靠性-生产者到消费者全链路.pdf", [("如何保证消息不丢失？", ["可靠", "确认", "持久化"])]),
    ("mq", "第 22 篇：消息幂等性-重复消费怎么办.pdf", [("消费者重复消费怎么处理？", ["幂等", "去重", "重复"])]),
    ("mq", "第 23 篇：消息顺序性-保证不了的真相.pdf", [("如何保证消息顺序消费？", ["顺序", "分区", "队列"])]),
    ("mq", "第 24 篇：Kafka 深度-为什么 Kafka 这么快.pdf", [("Kafka 为什么吞吐量这么高？", ["Kafka", "顺序写", "零拷贝", "批量"])]),
    ("mq", "第 25 篇：RocketMQ-电商场景的首选.pdf", [("RocketMQ 适合什么业务场景？", ["RocketMQ", "事务消息", "电商"])]),
    ("mq", "第 26 篇：RabbitMQ 与 MQ 选型-三大 MQ 怎么选.pdf", [("RabbitMQ、Kafka、RocketMQ 怎么选型？", ["选型", "RabbitMQ", "Kafka", "RocketMQ"])]),
    ("jvm", "第 27 篇：JVM 内存结构-Java 程序运行时数据存在哪 (1).pdf", [("JVM 内存结构分为哪几部分？", ["堆", "栈", "方法区", "程序计数器"])]),
    ("jvm", "第 28 篇：垃圾回收-JVM 怎么打扫卫生.pdf", [("常见的垃圾回收算法有哪些？", ["标记清除", "复制", "标记整理", "GC"])]),
    ("jvm", "第 29 篇：类加载与双亲委派-class 文件怎么进 JVM.pdf", [("双亲委派模型是什么？", ["双亲委派", "类加载器", "Bootstrap"])]),
    ("spring", "第 30 篇：Spring Bean 生命周期-Spring 怎么养一个 Bean.pdf", [("Spring Bean 的生命周期是怎样的？", ["Bean", "初始化", "后置处理器", "销毁"])]),
    ("spring", "第 31 篇：循环依赖-Spring 怎么解决鸡生蛋蛋生鸡.pdf", [("Spring 怎么解决循环依赖？", ["循环依赖", "三级缓存", "提前暴露"])]),
    ("spring", "第 32 篇：AOP 与动态代理-Spring 最强大的扩展机制.pdf", [("Spring AOP 的实现原理是什么？", ["AOP", "动态代理", "切面", "JDK", "CGLIB"])]),
]

# 新增知识题（每篇 1-2 题，关键词尽量用抽取文本中存在的词）
new_knowledge = [
    ("concurrency", "Java并发编程面试题.pdf", [
        ("Java 并发编程中多线程有哪些基础知识点？", ["多线程", "线程", "并发"]),
        ("线程安全问题是怎么产生的？", ["线程", "共享", "安全"]),
    ]),
    ("concurrency", "第 02 篇：JMM-并发三大问题的根源.pdf", [
        ("为什么要有 JMM？", ["JMM", "内存模型", "跨平台"]),
        ("JMM 的主要特性有哪些？", ["JMM", "有序性", "内存模型"]),
    ]),
    ("concurrency", "第 03 篇：synchronized-从无锁到重量级锁.pdf", [
        ("为什么要做锁升级？", ["偏向锁", "锁升级", "监视器"]),
        ("synchronized 和 CAS 有什么区别？", ["synchronized", "CAS", "锁"]),
    ]),
    ("concurrency", "第 04 篇：volatile-轻量级的可见性保证.pdf", [
        ("volatile 和 synchronized 有什么区别？", ["volatile", "synchronized", "锁"]),
        ("volatile 适合什么场景？", ["volatile", "synchronized", "内存"]),
    ]),
    ("concurrency", "第 05 篇：CAS-乐观锁的底层武器.pdf", [
        ("CAS 的实现原理是什么？", ["CAS", "AtomicInteger", "乐观锁"]),
        ("CAS 竞争激烈时会有什么问题？", ["CAS", "自旋", "原子"]),
    ]),
    ("concurrency", "第 06 篇：AQS-所有锁的骨架.pdf", [
        ("AQS 是怎么实现线程排队的？", ["AQS", "队列", "等待"]),
        ("AQS 依赖哪些基本机制？", ["AQS", "CAS", "state"]),
    ]),
    ("concurrency", "第 07 篇：ReentrantLock-AQS 的最佳实践.pdf", [
        ("ReentrantLock 的可重入是怎么实现的？", ["ReentrantLock", "AQS", "重入"]),
    ]),
    ("concurrency", "第 08 篇：线程池-并发的基础设施.pdf", [
        ("线程池的执行流程是怎样的？", ["核心线程", "队列", "拒绝策略"]),
        ("线程池的拒绝策略有哪些？", ["拒绝策略", "线程池", "队列"]),
    ]),
    ("concurrency", "第 09 篇：ThreadLocal-线程的专属抽屉.pdf", [
        ("ThreadLocal 的实现原理是什么？", ["ThreadLocal", "线程", "变量"]),
        ("ThreadLocal 怎么解决数据隔离？", ["ThreadLocal", "线程", "隔离"]),
    ]),
    ("concurrency", "第 10 篇：分布式锁-从单机到分布式的跨越.pdf", [
        ("分布式锁的加锁思路是什么？", ["分布式锁", "SETNX", "Redis"]),
        ("分布式锁的锁过期问题怎么处理？", ["分布式锁", "过期", "Redis"]),
    ]),
    ("redis", "第 11 篇：Redis 数据结构-凭什么这么快.pdf", [
        ("Redis 有哪些数据结构？", ["Redis", "数据结构", "String"]),
    ]),
    ("redis", "第 12 篇：Redis 持久化-数据不丢的秘密.pdf", [
        ("Redis 的 RDB 持久化是什么？", ["RDB", "快照", "持久化"]),
        ("Redis 的 AOF 持久化是什么？", ["AOF", "日志", "持久化"]),
    ]),
    ("redis", "第 13 篇：缓存三大问题-击穿、穿透、雪崩.pdf", [
        ("缓存击穿怎么解决？", ["击穿", "缓存", "过期"]),
        ("缓存穿透怎么解决？", ["穿透", "缓存", "不存在"]),
    ]),
    ("redis", "第 14 篇：缓存一致性-保证不了的真相.pdf", [
        ("更新数据库后应该先删缓存还是先更新缓存？", ["缓存", "数据库", "一致性"]),
    ]),
    ("redis", "第 15 篇：Redis 集群-主从、哨兵、Cluster.pdf", [
        ("Redis 主从复制是怎么工作的？", ["主从", "复制", "Redis"]),
        ("Redis 哨兵有什么作用？", ["哨兵", "主从", "Redis"]),
    ]),
    ("mysql", "第 16 篇：MySQL 索引-B+树为什么能这么快.pdf", [
        ("为什么不用红黑树做索引？", ["B+树", "红黑树", "索引"]),
        ("什么是回表？覆盖索引怎么避免？", ["索引", "回表", "覆盖"]),
    ]),
    ("mysql", "第 17 篇：MySQL 事务-ACID 背后的代价.pdf", [
        ("事务的隔离级别有哪些？", ["隔离", "事务", "读已提交"]),
        ("事务的隔离性是怎么实现的？", ["隔离性", "事务", "加锁"]),
    ]),
    ("mysql", "第 18 篇：MVCC-读不加锁的秘密.pdf", [
        ("MVCC 的多版本是怎么存储的？", ["MVCC", "版本", "undo"]),
        ("ReadView 的作用是什么？", ["ReadView", "MVCC", "版本"]),
    ]),
    ("mysql", "第 19 篇：MySQL 三大日志-binlog、redo、undo.pdf", [
        ("redo log 保证的是什么？", ["redo", "崩溃恢复", "日志"]),
        ("binlog 和 redo log 有什么区别？", ["binlog", "redo", "日志"]),
    ]),
    ("mysql", "第 20 篇：SQL 执行流程-一条 SQL 的完整旅程.pdf", [
        ("SQL 执行的步骤有哪些？", ["SQL", "解析", "优化"]),
        ("优化器在 SQL 执行中做什么？", ["优化器", "SQL", "执行"]),
    ]),
    ("mq", "第 21 篇：消息可靠性-生产者到消费者全链路.pdf", [
        ("消息从生产者到消费者怎么保证不丢？", ["消息", "确认", "持久化"]),
    ]),
    ("mq", "第 22 篇：消息幂等性-重复消费怎么办.pdf", [
        ("消息幂等有哪几种实现方案？", ["幂等", "消息", "消费"]),
    ]),
    ("mq", "第 23 篇：消息顺序性-保证不了的真相.pdf", [
        ("消息顺序性为什么难保证？", ["顺序", "消息", "队列"]),
    ]),
    ("mq", "第 24 篇：Kafka 深度-为什么 Kafka 这么快.pdf", [
        ("Kafka 的架构包含哪些组件？", ["Kafka", "topic", "partition"]),
        ("Kafka 的零拷贝是什么？", ["Kafka", "零拷贝", "PageCache"]),
    ]),
    ("mq", "第 25 篇：RocketMQ-电商场景的首选.pdf", [
        ("RocketMQ 和 Kafka 有什么区别？", ["RocketMQ", "Kafka", "事务消息"]),
    ]),
    ("mq", "第 26 篇：RabbitMQ 与 MQ 选型-三大 MQ 怎么选.pdf", [
        ("RabbitMQ 的交换机是什么？", ["RabbitMQ", "交换机", "消息"]),
    ]),
    ("jvm", "第 27 篇：JVM 内存结构-Java 程序运行时数据存在哪 (1).pdf", [
        ("对象 new 出来存在 JVM 的哪里？", ["堆", "JVM", "对象"]),
        ("JVM 的方法区和栈各存什么？", ["方法区", "栈", "JVM"]),
    ]),
    ("jvm", "第 28 篇：垃圾回收-JVM 怎么打扫卫生.pdf", [
        ("怎么判断对象是不是垃圾？", ["可达性分析", "引用", "GC"]),
        ("G1 和 CMS 有什么区别？", ["G1", "CMS", "GC"]),
    ]),
    ("jvm", "第 29 篇：类加载与双亲委派-class 文件怎么进 JVM.pdf", [
        ("类加载过程分为哪几步？", ["类加载", "加载", "JVM"]),
        ("为什么要双亲委派？", ["双亲委派", "类加载器", "安全"]),
    ]),
    ("spring", "第 30 篇：Spring Bean 生命周期-Spring 怎么养一个 Bean.pdf", [
        ("Spring 是怎么创建 Bean 的？", ["Bean", "Spring", "创建"]),
    ]),
    ("spring", "第 31 篇：循环依赖-Spring 怎么解决鸡生蛋蛋生鸡.pdf", [
        ("Spring 的三级缓存分别存什么？", ["三级缓存", "循环依赖", "代理"]),
    ]),
    ("spring", "第 32 篇：AOP 与动态代理-Spring 最强大的扩展机制.pdf", [
        ("JDK 动态代理和 CGLIB 有什么区别？", ["JDK", "CGLIB", "动态代理"]),
    ]),
    ("project", "LocalMind_从0到1项目笔记.md", [
        ("Local Mind 的评测脚本入口是什么？", ["retrieval_eval", "评估", "local_mind"]),
        ("Local Mind 的知识库是怎么入库的？", ["local_mind", "入库", "向量"]),
    ]),
    ("project", "LocalMind_面试36问标准回答.md", [
        ("Local Mind 项目有哪些评测指标？", ["评测", "指标", "RAG"]),
        ("Local Mind 是怎么做混合检索的？", ["检索", "RAG", "向量"]),
    ]),
]

# CHAT 闲聊（原有 8 + 新增 7）
chat_samples = [
    "你好", "谢谢你的解答", "你能帮我做什么？", "早上好呀", "今天天气真不错",
    "讲一个关于程序员的笑话", "你是谁开发的？", "辛苦了，先休息一下吧",
    "好的", "再见", "拜拜", "嗯嗯，明白了", "没事了", "帮了大忙了", "明天见",
]

entries = []
# 知识题
for cat, src, qas in existing_knowledge + new_knowledge:
    for q, kws in qas:
        entries.append({
            "category": cat, "question": q,
            "expected_keywords": kws, "expected_source": src,
            "require_source": True, "keyword_threshold": 0.3,
            "expected_intent": "KNOWLEDGE",
        })
# 闲聊
for c in chat_samples:
    entries.append({"category": "chat", "question": c, "expected_intent": "CHAT"})

# 校验：每个知识题至少 1 个关键词要出现在源文档文本里（注意 OCR 缺字，如"可见性"→"可性"）
print("=== 关键词存在性校验（至少 1 个命中才算有效）===")
missing = []
text_by_src = {}
for e in entries:
    if e.get("expected_intent") != "KNOWLEDGE":
        continue
    src = e["expected_source"]
    text = notes_by_source.get(src, "")
    text_by_src[src] = len(text)
    if not text:
        missing.append((e["question"], src, "【源文档未找到】"))
        continue
    hit = [k for k in e["expected_keywords"] if k and k in text]
    if not hit:
        missing.append((e["question"], src, "【关键词全部未命中】"))
        print(f"  ✗ {e['question'][:28]} <- {src}")

print(f"\n知识题: {sum(1 for e in entries if e['expected_intent']=='KNOWLEDGE')} | 闲聊: {sum(1 for e in entries if e['expected_intent']=='CHAT')} | 总: {len(entries)}")
print(f"源文档缺失/关键词全未命中: {len(missing)}")
for m in missing[:20]:
    print("   ", m)

out = ROOT / "test" / "eval_dataset.json"
out.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n已写入: {out}（{len(entries)} 条）")
