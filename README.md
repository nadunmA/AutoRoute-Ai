# AutoRoute AI ⚡

> **Quality-Constrained, Cost-Aware Adaptive Routing Gateway with Validation-Gated Escalation for Code Tasks**

AutoRoute AI is an intelligent, OpenAI-compatible API gateway designed to optimize the trade-off between inference cost, latency, and output quality. Instead of blindly routing all requests to expensive frontier cloud models (e.g., GPT-4o, Claude 3.5 Sonnet), AutoRoute AI dynamically assesses task complexity using a trained ML router. Simpler tasks are served locally using quantized Small Language Models (SLMs) running natively on edge hardware (e.g., Apple Silicon via Ollama). 

Generated outputs are strictly verified through an isolated validation sandbox (AST syntax checks, execution timeouts, unit testing). If and only if the local SLM fails validation, the request is escalated to a frontier cloud model with failover logging.

---

## 🏛️ System Architecture

```text
Client Request (OpenAI-compatible /v1/chat/completions)
                     │
                     ▼
         FastAPI Routing Gateway
                     │
         ┌───────────┴───────────┐
         │ Semantic Cache Check  │ ── [Cache Hit] ──► Return Cached Response
         └───────────┬───────────┘
                     │ [Cache Miss]
                     ▼
            ML Task Classifier
         (MiniLM Embeddings + Router)
                     │
         ┌───────────┴────────────────┐
         │                            │
   [Local Route]                [Cloud Route]
         │                            │
         ▼                            ▼
  Ollama SLM (Local)             OpenAI API
  (Qwen2.5-Coder 1.5B)                │
         │                            │
         ▼                            │
  Validation Sandbox                  │
  (AST + Pytest + Docker)             │
         │                            │
    ┌────┴────┐                       │
 [Pass]     [Fail - Escalation]       │
    │         │                       │
    │         └───────────────────────┼──────► Return Cloud Response
    ▼                                 │
Return Local Response                 ▼
                        Logging, Metrics & Analytics
```

---

## 🎯 Key Objectives

1. **Adaptive Complexity Routing:** Classify incoming coding prompts to decide whether a local SLM is sufficient.
2. **Validation-Gated Escalation:** Ensure local outputs pass rigorous syntax and unit testing before responding; seamlessly cascade to cloud models upon failure.
3. **OpenAI API Compatibility:** Act as a drop-in proxy for existing LLM applications (`base_url="http://localhost:8000/v1"`).
4. **Empirical Benchmarking on Low-Resource Hardware:** Evaluate real-world cost vs. latency vs. pass@1 retention on standard datasets (HumanEval, MBPP) on an 8GB M2 Apple Silicon device.

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.12+, FastAPI, Pydantic v2, Uvicorn, HTTPX |
| **Local LLM** | Ollama, Qwen2.5-Coder 1.5B (quantized, Metal acceleration) |
| **Cloud LLM** | OpenAI API (`gpt-4o-mini`, `gpt-4o`) |
| **ML & Routing** | Scikit-learn (Logistic Regression / XGBoost), Sentence-Transformers (`all-MiniLM-L6-v2`) |
| **Cache & RAG** | PostgreSQL + `pgvector`, `rank-bm25` (Hybrid Retrieval) |
| **Validation** | Python `ast`, Docker Sandbox, Pytest, Subprocess isolation |
| **Evaluation** | HumanEval, MBPP, Hugging Face Datasets |
| **DevOps & Tooling**| Docker, Docker Compose, `uv`, `ruff` |

---

## 🚀 Quickstart

### 1. Prerequisites
- Python 3.12+
- Docker installed and running
- [Ollama](https://ollama.com) installed with `qwen2.5-coder:1.5b`:
  ```bash
  ollama pull qwen2.5-coder:1.5b
  ```

### 2. Environment Setup
```bash
# Clone and enter the repository
git clone https://github.com/nadunalgoda/autoroute-ai.git
cd autoroute-ai

# Create virtual environment with Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### 3. Run the Gateway
```bash
uvicorn autoroute.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Test the health check endpoint:
```bash
curl http://localhost:8000/health
```

---

## 🔬 Benchmark Methodology

AutoRoute AI benchmarks 5 distinct routing strategies across **HumanEval (164 problems)** and **MBPP (~974 problems)**:

- **Approach A (Always Cloud):** Upper bound baseline using frontier models (100% cloud calls).
- **Approach B (Always Local):** Lower bound baseline using local SLM (0% cloud calls).
- **Approach C (Random Route):** Stochastic 50/50 baseline.
- **Approach D (Heuristic Rule-Based):** Handcrafted rule baseline (prompt length, keyword patterns).
- **Approach E (AutoRoute Adaptive ML):** Trained classifier with validation-gated escalation.

### Primary Metrics
- **Pass@1:** Accuracy retention compared to Always-Cloud.
- **Cloud Call Ratio:** Percentage of total requests escalated to paid cloud models.
- **p50 / p95 Latency:** Latency distribution including escalation timeout penalties.
- **Cost per 1k Requests:** Actual compute & token savings.

---

## ⚠️ Honest Limitations & Scope

- **Validation Scope:** Current sandbox validation targets Python code tasks where automated test assertions and syntax trees can be checked programmatically.
- **Escalation Latency Penalty:** When local inference fails and escalates to cloud, total latency equals $(\text{Local Latency} + \text{Validation Timeout} + \text{Cloud Latency})$. System benchmarks explicitly report p95/p99 tail latency.
- **Hardware Target:** Benchmarks are calibrated for 8GB Apple Silicon (M2); absolute latencies may vary on discrete GPU servers.

---

## 📜 Prior Work & References
- *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* (Chen et al., 2023)
- *RouteLLM: Learning to Route LLMs with Preference Data* (Ong et al., LMSYS, 2024)
- *Evaluating Large Language Models Trained on Code* (HumanEval, Chen et al., 2021)
