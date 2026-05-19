# MemoryBank on LoCoMo (vLLM + Qwen2.5-3B-Instruct)

把论文 *MemoryBank: Enhancing Large Language Models with Long-Term Memory* (Zhong et al., 2023) 中的方法搬到 LoCoMo benchmark (Maharana et al., 2024) 上跑，使用开源模型 (默认 `Qwen/Qwen2.5-3B-Instruct`) 通过 vLLM 的 OpenAI 兼容服务进行推理。

整体流程严格遵循 MemoryBank 原始仓库
(https://github.com/zhongwanjun/MemoryBank-SiliconFriend) 的设计：

1. **Memory storage**: 每个 session 保存 (a) 原始多轮对话, (b) 该 session 的事件摘要 (summary), (c) 当日用户性格分析 (daily personality)。
2. **Global summary**: 把所有 daily 摘要合成 global event summary 和 global personality。
3. **Memory retrieval**: 用 sentence-transformers (默认 `all-MiniLM-L6-v2`) 对每段记忆 (turn / event summary) 编码，FAISS 近邻检索 top-k。
4. **Question answering**: 把 retrieved memory + global summaries 拼到 prompt 里，让 vLLM 上的开源模型回答 LoCoMo 的 QA。
5. **Evaluation**: 输出每条样本预测，再用 token-level F1 / EM 打分（按 LoCoMo 论文 Table 4 的方式），并按 category 分桶。

LoCoMo benchmark 有 5 个 QA category：1=single-hop, 2=multi-hop, 3=temporal, 4=open-domain, 5=adversarial。Category 5 用 `adversarial_answer` 字段做 ground truth。

---

## 1. 安装

```bash
# Python 3.10+
pip install -r requirements.txt
```

## 2. 起 vLLM 服务

新开一个终端，跑：

```bash
bash scripts/serve_vllm.sh
```

里面就是：

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-3B-Instruct \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85 \
    --dtype bfloat16
```

默认监听 `http://localhost:8000/v1`，OpenAI 兼容。

## 3. 下载 LoCoMo 数据

```bash
mkdir -p data
curl -L -o data/locomo10.json \
    https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
```

## 4. 第一步：构建 memory bank（事件摘要 + 性格分析）

对每个 conversation 的每个 session 生成 daily summary 和 daily personality，再聚合 global summary 和 global personality。所有结果落到 `outputs/memory_bank.json`。

```bash
python -m src.build_memory \
    --data data/locomo10.json \
    --out outputs/memory_bank.json \
    --vllm-base http://localhost:8000/v1 \
    --model Qwen/Qwen2.5-3B-Instruct
```

## 5. 第二步：建索引 + 跑 QA

对每个 conversation 用 sentence-transformers + FAISS 建一个独立的 index（turn-level + event-summary-level 都索引），然后对每个 QA 检索 top-k 拼到 prompt 里让模型回答。

```bash
python -m src.run_qa \
    --data data/locomo10.json \
    --memory outputs/memory_bank.json \
    --out outputs/predictions.json \
    --vllm-base http://localhost:8000/v1 \
    --model Qwen/Qwen2.5-3B-Instruct \
    --top-k 10 \
    --embed-model sentence-transformers/all-MiniLM-L6-v2
```

## 6. 第三步：评估

```bash
python -m src.evaluate \
    --predictions outputs/predictions.json \
    --data data/locomo10.json
```

会打印 overall F1 / EM / Recall，并按 category 分桶。

---

## 项目结构

```
memorybank_locomo/
├── README.md
├── requirements.txt
├── scripts/
│   └── serve_vllm.sh
└── src/
    ├── __init__.py
    ├── llm_client.py        # 调 vLLM OpenAI 兼容服务的轻量 client
    ├── prompts.py           # MemoryBank 论文里的 prompt 模板（事件摘要、性格分析、QA）
    ├── locomo_data.py       # LoCoMo dataset 加载与展平
    ├── build_memory.py      # 步骤 1：daily/global summary + personality
    ├── retriever.py         # sentence-transformers + FAISS 检索器
    ├── run_qa.py            # 步骤 2：检索 + QA 推理
    └── evaluate.py          # 步骤 3：F1/EM 评估
```

## 备注

- 所有 prompt 模板都参考 MemoryBank 原论文 §3.1 和原仓库 `summarize_memory.py` 的写法（"Summarize the events and key information…"，"Based on the following dialogue, please summarize the user's personality traits and emotions…"）。
- Qwen2.5-3B-Instruct 上下文长 32k，但默认 vLLM 启动时设 `max-model-len 8192` 够用了；如果 conversation 很长可以调大。
- LoCoMo category 5 (adversarial) 的 ground-truth 是 `adversarial_answer`，标准做法是允许模型回答 "Not mentioned in the conversation"。`evaluate.py` 已经处理。
- 如果你只有 CPU，把 vLLM 换成 `transformers` 也可以，只要起一个 OpenAI 兼容服务即可（但 3B 在 CPU 上会很慢）。
