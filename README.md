# AutoRoute AI ⚡

![AutoRoute Top TUI Dashboard](assets/dashboard.png)

> **Quality-Constrained, Cost-Aware Adaptive Routing Gateway with Validation-Gated Escalation for Code Tasks**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Ollama](https://img.shields.io/badge/Local_SLM-Qwen2.5--Coder--1.5B-000000)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AutoRoute AI** is an intelligent, OpenAI-compatible API gateway designed to optimize the trade-off between inference cost, latency, and output quality. Instead of blindly routing all requests to expensive frontier cloud models (e.g., GPT-4o, GPT-4o-mini), AutoRoute AI dynamically assesses task complexity using a trained supervised ML router (`TF-IDF + Class-Balanced Logistic Regression`). Simpler tasks are served locally in `<1 ms` routing overhead using quantized Small Language Models (SLMs) running natively on edge hardware (Apple Silicon via Ollama).

Generated outputs are strictly verified through an isolated validation pipeline (Python `ast` syntax checks, execution timeouts, and subprocess/Docker sandbox testing). If and only if the local SLM fails validation—or if the local runtime is unavailable—the request is escalated transparently to a frontier cloud model with structured failover logging.

---

## 🏛️ System Architecture

```text
Client Request (OpenAI-compatible /v1/chat/completions)
                     │
                     ▼
         FastAPI Routing Gateway
                     │
                     ▼
        ML Confidence Router (<1 ms)
    (TF-IDF (1,2)-grams + Balanced LogReg)
                     │
         ┌───────────┴────────────────┐
         │                            │
  [P(Pass) >= 0.50]            [P(Pass) < 0.50]
   (Local Route)             (Direct Cloud Route)
         │                            │
         ▼                            ▼
  Ollama SLM (Local)             OpenAI API
 (Qwen2.5-Coder 1.5B)          (gpt-4o-mini)
         │                            │
         ▼                            │
  Validation Sandbox                  │
  (AST + Subprocess/Docker)           │
         │                            │
    ┌────┴────┐                       │
 [Pass]     [Fail / Offline]          │
    │         │                       │
    │         └───────────────────────┼──────► Return Cloud Response
    ▼                                 │
Return Local Response                 ▼
                        Non-Blocking JSONL Telemetry
```

---

## 🎯 Key Objectives

1. **Sub-Millisecond Adaptive Routing:** Classify incoming coding prompts using supervised ML probability estimation to decide whether a local 1.5B SLM can solve the task reliably.
2. **Validation-Gated Escalation & Graceful Degradation:** Ensure local outputs pass rigorous AST syntax and unit-test verification before responding; seamlessly cascade to cloud models upon validation failure or runtime downtime.
3. **OpenAI API Compatibility:** Act as a drop-in proxy for existing LLM clients (`base_url="http://localhost:8000/v1"`).
4. **Empirical Benchmarking on Low-Resource Hardware:** Evaluate real-world cost vs. latency vs. Pass@1 retention across standard coding benchmarks (HumanEval, MBPP) on an 8GB M2 MacBook Air.

---

## 🛠️ Technology Stack

| Layer             | Technologies                                                               |
| :---------------- | :------------------------------------------------------------------------- |
| **Backend & API** | Python 3.12+, FastAPI, Pydantic v2, Uvicorn, HTTPX                         |
| **Local LLM**     | Ollama, `qwen2.5-coder:1.5b` (Q4_K_M, Metal acceleration)                  |
| **Cloud LLM**     | OpenAI API (`gpt-4o-mini` / configurable frontier endpoint)                |
| **ML & Routing**  | Scikit-learn (TfidfVectorizer + LogisticRegression), Pandas, NumPy, Joblib |
| **Validation**    | Python `ast`, Isolated Subprocess & Docker Sandbox, Execution Timeouts     |
| **Telemetry**     | Async FastAPI BackgroundTasks, Structured JSONL Decision & Cost Logs       |
| **Evaluation**    | OpenAI HumanEval (164 problems), MBPP, Hugging Face `datasets`             |

---

## 📊 Empirical Benchmark Results (HumanEval — 164 Tasks)

Evaluated across the complete 164-problem OpenAI HumanEval dataset running locally on consumer Apple Silicon hardware (**MacBook Air M2, 8GB Unified Memory**) with `qwen2.5-coder:1.5b`:

| Routing Strategy                    | Local Routed ($0 Cost) | Direct Cloud Escalation | Local Pass@1 Accuracy |     Wasted Local Failures     |
| :---------------------------------- | :--------------------: | :---------------------: | :-------------------: | :---------------------------: |
| **Heuristic Baseline (Approach D)** |   163 / 164 (99.4%)    |     1 / 164 (0.6%)      |   112 / 164 (68.3%)   |     52 failed local runs      |
| **ML Adaptive Router (Approach E)** | **112 / 164 (68.3%)**  |  **52 / 164 (31.7%)**   | **95 / 112 (84.8%)**  | **Only 17 failed local runs** |

<p align="center">
  <img src="assets/accuracy_comparison.png" width="49%" alt="Local Pass@1 Accuracy Comparison" />
  <img src="assets/routing_distribution.png" width="49%" alt="HumanEval Routing Distribution" />
</p>

### Key Empirical Findings

- **+16.5% Jump in Local Execution Reliability:** Filtering out high-risk algorithmic prompts raised local Pass@1 accuracy from **68.3% to 84.8%**.
- **67.3% Reduction in Wasted Local Compute:** Prevented 35 doomed local inference runs by escalating complex tasks directly to the cloud in `<1 ms`.
- **68.3% Pure Local Offload:** Resolved over two-thirds of coding tasks locally at **$0 API cost**.

### Held-Out Test Set Classifier Metrics (80/20 Stratified Split)

- **Precision (Local Class):** 76.0%
- **Recall (Local Retention):** 82.6%
- **F1-Score:** 79.2%
- **Accuracy:** 69.7%

---

## 📁 Project Structure

```text
autoroute-ai/
├── assets/
│   ├── accuracy_comparison.png     # HumanEval Pass@1 baseline vs ML router plot
│   ├── dashboard.png               # Real-time TOKENTOP-style TUI Observability Dashboard screenshot
│   └── routing_distribution.png    # Task routing distribution pie chart
├── benchmarks/
│   ├── loader.py                   # Hugging Face benchmark dataset loader (HumanEval & MBPP)
│   ├── runner.py                   # Automated HumanEval evaluation & sandbox harness
│   ├── runner_mbpp.py              # Automated Google MBPP out-of-distribution benchmark runner
│   └── plot_results.py             # 300 DPI publication chart generator
├── cli/
│   ├── chat.py                     # Interactive terminal chat testing client (`autoroute`)
│   └── dashboard.py                # Real-time TOKENTOP-style TUI Observability Dashboard (`autoroute top`)
├── data/
│   ├── generate_polyglot_dataset.py# Synthetic & balanced polyglot benchmark generator
│   ├── humaneval_baseline.jsonl    # Heuristic baseline execution telemetry (164 tasks)
│   ├── humaneval_ml_router.jsonl   # ML adaptive router execution telemetry (164 tasks)
│   ├── mbpp_ml_router.jsonl        # Google MBPP out-of-distribution benchmark telemetry
│   ├── polyglot_benchmark.jsonl    # Curated multi-language task dataset (JS, Java, Go, Python)
│   └── semantic_cache.db           # SQLite vector store for persistent semantic caching
├── logs/
│   ├── gateway.log                 # Gateway operational and diagnostic log stream
│   └── gateway_decisions.jsonl     # Structured async JSONL decision telemetry (ROI, latency, AST status)
├── models/
│   ├── router.joblib               # Hybrid multimodal ML router (Text TF-IDF + Categorical One-Hot)
│   └── router_python_v1.joblib     # Preserved v1 baseline model (HumanEval Python-only)
├── src/autoroute/
│   ├── api/
│   │   ├── app.py                  # FastAPI gateway, polyglot routing orchestration & fallback logic
│   │   └── schemas.py              # OpenAI-compatible Pydantic request/response schemas
│   ├── cache/
│   │   └── semantic_cache.py       # In-memory vectorized cosine similarity cache with SQLite persistence
│   ├── core/
│   │   ├── config.py               # Environment-driven Pydantic settings & threshold configs
│   │   └── logger.py               # Async JSONL decision telemetry & cost-saving analytics
│   ├── providers/
│   │   ├── ollama_client.py        # Async local Ollama client (qwen2.5-coder:1.5b)
│   │   └── openai_client.py        # Model-agnostic cloud frontier client (OpenAI, Groq, DeepSeek, Gemini)
│   ├── router/
│   │   ├── heuristics.py           # Rule-based baseline router (Approach D)
│   │   ├── ml_router.py            # In-memory hybrid ML probability router (Approach E)
│   │   └── train.py                # Stratified multimodal training & evaluation pipeline
│   └── validation/
│       ├── ast_checker.py          # Python AST syntax & declaration validator
│       ├── detector.py             # Polyglot language detector & clean code block extractor
│       ├── polyglot.py             # Universal syntax validator (Python, JS/TS, Go, Java, Rust, SQL)
│       └── sandbox.py              # Timeout-enforced isolated code execution sandbox
├── tests/
│   ├── test_health.py              # Health check endpoint unit tests
│   └── test_validation.py          # AST syntax & sandbox verification tests
├── LICENSE                         # MIT Open Source License
├── pyproject.toml                  # PEP 621 package metadata, CLI entry points & dependencies
└── README.md                       # Comprehensive project documentation, benchmarks & architectural guide                     # Comprehensive project documentation & empirical benchmarks
```

---

## 🚀 Quickstart

### 1. Prerequisites

- Python 3.12+
- Ollama installed and running locally with `qwen2.5-coder:1.5b`:
  ```bash
  ollama pull qwen2.5-coder:1.5b
  ollama serve
  ```

### 2. Environment Setup

```bash
# Clone and enter the repository
git clone https://github.com/nadunmA/autoroute-ai.git
cd autoroute-ai

# Create virtual environment with Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies in editable mode
pip install -e ".[dev,benchmarks,ml]"
```

### 3. Run the Gateway

```bash
uvicorn autoroute.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Test the health check endpoint:

```bash
curl http://localhost:8000/health
```

Send an OpenAI-compatible chat completion request:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "def square_elements(lst: list[int]) -> list[int]:\n    \"\"\"Return a list with squares of each number.\n    >>> square_elements([1, 2, 3])\n    [1, 4, 9]\n    \"\"\""
      }
    ]
  }'
```

### 4. Interactive Terminal Chat Client

Start the interactive polyglot chat client with real-time routing telemetry:

```bash
python cli/chat.py
```

### 5. Real-Time Observability Dashboard (`autoroute-top`)

Launch the live terminal telemetry monitor to track routing ratios, ROI cost savings, cache hit rates, and AST rescue events in real time:

```bash
autoroute top
```

---

## 🔬 Benchmark Methodology & Training

AutoRoute AI evaluates routing strategies across HumanEval (164 problems):

- **Approach A (`always_cloud`):** Upper bound baseline routing 100% of requests to frontier cloud models.
- **Approach B (`always_local`):** Lower bound baseline routing 100% of requests to the local SLM (0% cloud calls).
- **Approach D (`heuristic`):** Handcrafted rule-based baseline (prompt length, keyword complexity patterns).
- **Approach E (`adaptive`):** Supervised ML classifier (TF-IDF + Logistic Regression) with AST validation-gated escalation.

---

### 🌐 Polyglot Adaptive Router Performance (276 Multi-Language Tasks)

Evaluated using a hybrid feature matrix (`TF-IDF (1,2)-grams + Categorical Language/Category One-Hot Encoding`) with stratified 80/20 train/test evaluation across 8 programming languages:

| Metric                       |       Score       | Industry Interpretation                                            |
| :--------------------------- | :---------------: | :----------------------------------------------------------------- |
| **Accuracy**                 |     **78.6%**     | Overall correct routing decisions across unseen coding tasks       |
| **Precision (Local Class)**  |     **80.5%**     | When Router predicts Local SLM, it is correct >80% of the time     |
| **Recall (Local Retention)** |     **89.2%**     | Successfully retains ~90% of solvable code on-device ($0 API cost) |
| **F1-Score**                 |     **84.6%**     | Harmonic mean of routing precision and recall                      |
| **ROC-AUC**                  |     **0.829**     | High discriminative confidence separating simple vs. complex tasks |
| **5-Fold Cross-Validation**  | **76.8% (±3.0%)** | Stable generalization across out-of-fold partitions                |

> **Validation-Gated Guarantee:** Any false-positive local routing (~19.5% edge cases) is automatically caught by the multi-language Tree-sitter AST validator and escalated to the Cloud tier—ensuring 0% broken syntax reaches the user.

#### Evaluated Language Distribution:

- **Python**: 180 tasks (164 HumanEval execution baseline + 16 systems/web tasks)
- **JavaScript & TypeScript**: 32 tasks (React hooks, async utilities, DOM)
- **Java & Spring Boot**: 16 tasks (REST controllers, JPA entities, microservices)
- **Go (Golang)**: 16 tasks (HTTP handlers, goroutines, concurrency)
- **SQL, Rust, C++**: 32 tasks (Complex queries, memory management, systems)

---

### 🧪 Out-of-Distribution (OOD) Generalization — Google MBPP (50 Tasks)

Evaluated **zero-shot** (no MBPP fine-tuning or retraining) on 50 unseen tasks from the sanitized Google MBPP benchmark (`qwen2.5-coder:1.5b` on MacBook Air M2, cold cache):

| Metric                |        Result        | Observation                                                              |
| :-------------------- | :------------------: | :----------------------------------------------------------------------- |
| **Total Evaluated**   |     **50 tasks**     | Unseen single-function Python problems (`MBPP/11`–`MBPP/102`)            |
| **Local SLM Offload** | **50 / 50 (100.0%)** | Router recognized short utility prompts as edge-solvable (`$0` API cost) |
| **Zero-Shot Pass@1**  | **34 / 50 (68.0%)**  | Solved over two-thirds of unseen tasks locally with 0 AST syntax errors  |
| **Cloud Escalation**  |  **0 / 50 (0.0%)**   | Zero unnecessary frontier API calls on basic utility functions           |

> **Domain-Shift Insight:** Because the ML router was trained on multi-line HumanEval docstrings, concise 1-sentence MBPP prompts receive high local confidence scores ($P(\text{Pass}) \ge 0.50$). While this achieves 100% cost savings on standard utilities, niche combinatorial/number-theory prompts (`bell_number`, `is_woodall`) highlight an opportunity to incorporate algorithmic keyword embeddings in future router iterations.

### Re-train the ML Router

```bash
python src/autoroute/router/train.py
```

### Run the Automated Benchmark Harness

```bash
python benchmarks/runner.py
```

---

## ⚠️ Honest Limitations & Scope

- **Syntax vs. Execution Sandbox Scope:** Multi-language validation (`JavaScript`, `TypeScript`, `Java`, `Go`, `Rust`, `C++`, `SQL`) performs structural AST syntax verification via Tree-sitter, whereas full unit-test execution sandboxing currently targets Python workloads.
- **Synthetic vs. Execution-Verified Polyglot Labels:** While the 164 Python tasks are grounded in empirical HumanEval execution outcomes, the 112 multi-language samples use curated complexity labels; expanding empirical execution benchmarks across all 8 languages is a planned next step.
- **Escalation Latency Penalty:** When local inference fails AST validation and escalates to the cloud, total latency equals $(\text{Local Latency} + \text{Validation Overhead} + \text{Cloud Latency})$.
- **Hardware Target:** Benchmarks are calibrated for 8GB Apple Silicon (M2); absolute latencies will vary on discrete GPU servers.

---

## 📜 Prior Work & References

- _FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance_ (Chen et al., 2023)
- _RouteLLM: Learning to Route LLMs with Preference Data_ (Ong et al., LMSYS, 2024)
- _Evaluating Large Language Models Trained on Code_ (HumanEval, Chen et al., 2021)

---

## 👤 Author

**Nadun Algoda** — Full-Stack Developer

[Portfolio](https://nadunalgoda.me) · [GitHub](https://github.com/nadunmA) · [LinkedIn](https://www.linkedin.com/in/nadunal21/)
