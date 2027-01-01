# AutoRoute AI ⚡

<p align="center">
  <img src="assets/dashboard_hd.gif" width="95%" alt="AutoRoute Top TUI Dashboard" />
</p>

> **Quality-Constrained, Cost-Aware Adaptive Hybrid LLM Routing Gateway with Deterministic Validation-Gated Escalation & Continual Online Learning**

<p align="center">
  <a href="https://github.com/nadunmA/AutoRoute-Ai/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nadunmA/AutoRoute-Ai/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI&labelColor=161b22" alt="CI Pipeline" /></a>
  <a href="https://github.com/nadunmA/AutoRoute-Ai/releases"><img src="https://img.shields.io/github/v/release/nadunmA/AutoRoute-Ai?style=for-the-badge&logo=github&logoColor=white&label=Release&labelColor=161b22&color=2ea043" alt="Latest Release" /></a>
  <a href="https://github.com/nadunmA/AutoRoute-Ai"><img src="https://img.shields.io/badge/Snyk%20Code-0%20issues-2ea043?style=for-the-badge&logo=snyk&logoColor=white&labelColor=161b22" alt="Snyk Code" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-388bfd?style=for-the-badge&labelColor=161b22" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=161b22" alt="Python 3.12+" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" /></a>
  <a href="https://ollama.com/"><img src="https://img.shields.io/badge/Ollama-Qwen2.5--1.5B-6e40c9?style=for-the-badge&logo=ollama&logoColor=white&labelColor=161b22" alt="Ollama Qwen2.5-1.5B" /></a>
  <a href="Dockerfile"><img src="https://img.shields.io/badge/Docker-805MB_Slim-2496ED?style=for-the-badge&logo=docker&logoColor=white&labelColor=161b22" alt="Docker 805MB Slim" /></a>
</p>

**AutoRoute AI** is an OpenAI-compatible local-to-cloud API gateway built to cut LLM coding costs without sacrificing code quality. Instead of sending every prompt to expensive frontier APIs, AutoRoute AI combines a **vector semantic cache**, a **3-layer adaptive ML router**, and a **<1 ms deterministic syntax/AST validation gate** to offload routine coding tasks to a local Small Language Model (SLM) on consumer hardware (Apple Silicon via Ollama) at **$0 API cost**—while transparently escalating complex or invalid outputs to any OpenAI-compatible Cloud Frontier provider (OpenAI, Groq, DeepSeek, OpenRouter, or Gemini).

---

## ⚡ 3-Minute Quickstart

Drop AutoRoute AI in front of **Cursor, Cline, Continue, or any OpenAI SDK script** in under 3 minutes:

### 1. Clone & Install

```bash
git clone https://github.com/nadunmA/AutoRoute-Ai.git
cd AutoRoute-Ai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Pull a Local Model & Verify Setup (`autoroute doctor`)

```bash
ollama pull qwen2.5-coder:1.5b
autoroute doctor
```

> Configure models, thresholds, and providers in `autoroute.yaml`. Add `OPENAI_API_KEY=sk-...` to `.env` for live cloud escalation (or set `ENABLE_MOCK_CLOUD=true` in `.env` for explicit offline mock testing).

```dotenv
# Example .env — OpenRouter (or swap CLOUD_BASE_URL for OpenAI / Groq / DeepSeek)
OPENAI_API_KEY=sk-or-v1-your-key-here
CLOUD_BASE_URL=https://openrouter.ai/api/v1
CLOUD_MODEL=openai/gpt-4o-mini
```

### 3. Start the Gateway Proxy

```bash
autoroute serve
# Or run via Docker Compose (optimized CPU-PyTorch image):
# docker compose up -d
```

### 4. Send Your First Streaming Request (or Connect Your IDE)

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "autoroute-default",
    "stream": true,
    "messages": [{"role": "user", "content": "Write a python function to reverse a string"}]
  }'
```

Point **Cursor / Cline / Continue / OpenAI Python SDK** to:

```text
base_url = "http://localhost:8000/v1"
```

<details>
<summary><b>IDE Integration Examples (VS Code Continue & Cline)</b></summary>

**VS Code Continue** (`~/.continue/config.yaml`) — _Chat/Edit mode enables true `$0` Local + Cloud hybrid routing:_

```yaml
name: AutoRoute AI
version: 1.0.0
schema: v1
models:
  - name: AutoRoute Gateway
    provider: openai
    model: autoroute-default
    apiBase: http://localhost:8000/v1
    apiKey: sk-autoroute # Dummy value; gateway reads your real key from .env
```

**VS Code Cline** _(Settings → API Configuration):_

- **API Provider:** `OpenAI Compatible`
- **Base URL:** `http://localhost:8000/v1`
- **API Key:** `sk-autoroute` _(dummy value)_
- **Model ID:** `autoroute-default`

> Cline attaches `tools` to agent requests; AutoRoute AI uses native `tool_calls` SSE passthrough to route tool payloads directly to Cloud without breaking agent JSON schemas.

</details>

### 5. Monitor Live Telemetry (`autoroute top`) & Terminal Chat (`autoroute chat`)

```bash
autoroute top   # Full-screen live TUI dashboard (VRAM + sparklines + ROI)
autoroute chat  # Interactive terminal chat client connected to the gateway
```

|   Key   | Action in `autoroute top`                                                         |
| :-----: | :-------------------------------------------------------------------------------- |
| **`f`** | Cycle request filter: `ALL → LOCAL → CACHE → CLOUD → RESCUED`                     |
| **`l`** | Toggle between **Unicode Latency Sparklines** and **Polyglot Language Breakdown** |
| **`q`** | Quit dashboard                                                                    |

> The header displays live **Gateway Online/Offline status**, **Ollama VRAM usage** (`/api/ps`), and **Projected `@100k/mo` ROI savings**.

---

## 🖥️ CLI Commands at a Glance

| Command                                              | Purpose                                                                                    |
| :--------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| `ollama serve`                                       | Start local Ollama runtime (if not already running in the background)                      |
| `autoroute doctor`                                   | Verify Ollama connectivity, local model, `.env` API key, and port `8000`                   |
| `autoroute serve`                                    | Start the OpenAI-compatible FastAPI gateway (`http://localhost:8000/v1`)                   |
| `uvicorn autoroute.api.app:app --reload --port 8000` | Run the gateway in dev mode with live hot-reload                                           |
| `autoroute top`                                      | Open the live full-screen TUI dashboard (`[f]` filter, `[l]` sparklines/langs, `[q]` quit) |
| `autoroute chat`                                     | Launch the interactive terminal chat client connected to the gateway                       |
| `docker compose up -d`                               | Start the slim 805 MB CPU-PyTorch gateway container via Docker                             |
| `pytest -v tests/`                                   | Run the full unit, polyglot, adaptive brain & shadow audit test suite                      |

---

## 🏛️ System Architecture

```text
Client / IDE / Agent (/v1/chat/completions — stream=True or False)
                              │
                              ▼
    Step 0: Vector Semantic Cache (all-MiniLM-L6-v2 + LRU Cache)
         [Cosine >= 0.88] ─────────────────────► Instant Response (~150ms, $0)
                              │ (Cache Miss)
                              ▼
    Step 1: 3-Layer Adaptive Self-Learning Brain (~1.9 ms)
      • Tool-Calling Guard: `tools` payload ────► Direct Cloud Route
      • Layer 3 (Episodic Failure Memory): Past fail sim >= 0.85 ► Direct Cloud
      • Layer 1 (Offline TF-IDF/One-Hot + Online SGD partial_fit)
      • Layer 2 (Epsilon-Greedy Canary Bandit: 10% boundary exploration)
                              │
             ┌────────────────┴────────────────┐
             │                                 │
    [P(Pass) >= 0.65]                 [P(Pass) < 0.65]
      (Local Route)                 (Direct Cloud Route)
             │                                 │
             ▼                                 ▼
     Ollama Edge SLM               Cloud Frontier Provider
   (Qwen2.5-Coder 1.5B)         (OpenAI / Groq / DeepSeek / etc.)
             │                                 │
     ┌───────┴────────┐                        ├──► Async Shadow Audit (10% sample)
[stream=True]   [stream=False]                 │    Background Local Ollama + AST Gate
     │                ▼                        │    └─► logs/shadow_audits.jsonl
     │     Polyglot AST / Syntax Gate          │        + partial_fit(1) if over-escalated
     │       (Python AST, Node, Braces)        │        (Zero user latency impact)
     │           ┌────┴────┐                   │
     │        [Pass]    [Fail / Offline]       │
     │           │         │                   │
     │     Online SGD      └───────────────────┼──► Cloud Rescue (↻ ESCALATED)
     │     partial_fit(1)  partial_fit(0) +    │    + Record Failure Pattern
     │           │         Failure Memory      │
     ▼           ▼                             ▼
        Return Response / SSE Stream + Async JSONL Telemetry
                              │
                              ▼
             Live TUI Dashboard (`autoroute top`)
```

---

## 🛠️ Technology Stack

| Layer                       | Technologies                                                                                                                                                        |
| :-------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Backend & API**           | Python 3.12+, FastAPI, Pydantic v2, Uvicorn, HTTPX, OpenAI SSE Streaming                                                                                            |
| **Configuration**           | Unified `autoroute.yaml` + `.env` / ENV precedence (`pydantic-settings`, PyYAML)                                                                                    |
| **Local Edge SLM**          | Ollama (`qwen2.5-coder:1.5b` Q4_K_M, Apple Silicon Metal), `asyncio.Semaphore` concurrency pooling (`LOCAL_MAX_CONCURRENT`)                                         |
| **Cloud Frontier**          | Model-agnostic OpenAI-compatible client (OpenAI, Groq, DeepSeek, OpenRouter, Gemini) with native `tool_calls` & `usage` SSE passthrough                             |
| **ML & Adaptive Brain**     | Scikit-learn (`ColumnTransformer`, `TfidfVectorizer`, `LogisticRegression`, `HashingVectorizer`, `SGDClassifier.partial_fit()`), Async Shadow Auditing, Joblib      |
| **Semantic Cache & Memory** | `SentenceTransformer("all-MiniLM-L6-v2")`, LRU Embedding Cache, SQLite WAL Mode                                                                                     |
| **Validation & Sandbox**    | Python `ast`, Node.js `--check`, Delimiter Balance Checker, Isolated Subprocess/Docker Sandbox                                                                      |
| **CLI & Observability**     | Rich Full-Screen TUI (`autoroute top`: `[f]`/`[l]` controls, latency sparklines, Ollama VRAM monitor), `autoroute doctor`, Async JSONL Logs (`shadow_audits.jsonl`) |
| **Infra & Testing**         | Docker (805 MB CPU-PyTorch slim image), Docker Compose, Pytest, GitHub Actions CI                                                                                   |

---

## 📊 Empirical Benchmarks & Real-World Calibration

### 1. Real-World IDE Calibration (120 Practical Prompts)

Evaluated across 120 curated real-world IDE prompts spanning **boilerplate, unit tests, refactoring, debugging, and distributed architecture** (`python benchmarks/calibrate_realworld.py --breakdown`):

|  Threshold   | Local Offload | Cloud Route | Accuracy  | Precision (Safe Local) |  Recall   | F1 Score  | Risky Local (FP) | Est. Saved / 100k Reqs |
| :----------: | :-----------: | :---------: | :-------: | :--------------------: | :-------: | :-------: | :--------------: | :--------------------: |
|    `0.35`    |     90.8%     |    9.2%     |   60.8%   |         56.9%          |  100.0%   |   72.5%   |        47        |        $109.00         |
|    `0.50`    |     86.7%     |    13.3%    |   63.3%   |         58.7%          |   98.4%   |   73.5%   |        43        |        $104.00         |
| **`0.65 ★`** |   **64.2%**   |  **35.8%**  | **72.5%** |       **68.8%**        | **85.5%** | **76.3%** |      **24**      |       **$77.00**       |

> **Calibration Finding:** Raising the default threshold from `0.50` to **`0.65`** boosted real-world accuracy by **+9.2%** (`63.3% → 72.5%`), raised safe local precision by **+10.1%**, and cut risky local false positives by **44%** (`43 → 24`)—routing **92% of boilerplate locally** and **75% of architecture prompts straight to Cloud**.

### 2. Gateway Latency Micro-Benchmarks (MacBook Air M2, 8GB RAM)

| Component                                   | Measured Latency | Notes                                                                          |
| :------------------------------------------ | :--------------: | :----------------------------------------------------------------------------- |
| **Cold Embedding (`all-MiniLM-L6-v2`)**     |    `7.68 ms`     | First-pass PyTorch inference                                                   |
| **LRU-Cached Embedding (in-request reuse)** | **`0.0004 ms`**  | **~20,000x faster** (eliminates redundant encodes across cache/failure checks) |
| **3-Layer Adaptive Brain Decision**         |  **`1.93 ms`**   | Episodic failure check + offline/online probability blending                   |
| **Semantic Cache Hit (End-to-End)**         |  **`~150 ms`**   | `$0` API cost, 0 local LLM generation                                          |

### 3. HumanEval Benchmark (Leak-Free Held-Out Split & Baseline)

Evaluated strictly on the **32 unseen held-out HumanEval tasks** excluded from `models/router.joblib` training (`python benchmarks/runner.py --split heldout`, calibrated `threshold = 0.65` on Apple Silicon M2 with `qwen2.5-coder:1.5b`, Semantic Cache = `0` hits, Adaptive Brain Online Learning + Canary Bandit active across `Gen-3 → Gen-16`):

| Routing Strategy (`n = 32` Unseen Held-Out) | Local Routed ($0 Cost) | Cloud Routed  | Local Pass@1 Accuracy | Overall Pass@1 |
| :------------------------------------------ | :--------------------: | :-----------: | :-------------------: | :------------: |
| **Local Baseline (Same 32 Tasks)**          |    32 / 32 (100.0%)    |       0       |   23 / 32 (71.9%)     |     71.9%      |
| **AutoRoute AI (`threshold=0.65`)**         |  **13 / 32 (40.6%)**   | **19 (59.4%)** | **12 / 13 (92.3%)**  |   **81.2%**    |

- **+20.4 Percentage Points Jump in Unseen Local Execution Reliability** (`71.9% → 92.3%`) with **zero train/test leakage**.
- **Sample-Size & Isolation Note:** `n = 32` (13 local routes) is a small held-out sample; run the gateway with `ENABLE_ONLINE_LEARNING=false ENABLE_SEMANTIC_CACHE=false ENABLE_SHADOW_AUDIT=false` if benchmarking static `models/router.joblib` in isolation without Canary Bandit exploration.

<details>
<summary><b>Historical Full-Set Run (164 Tasks @ v0.2.0 Threshold 0.50 — includes ~80% training split)</b></summary>

| Routing Strategy                    | Local Routed ($0 Cost) | Direct Cloud Escalation | Local Pass@1 Accuracy |     Wasted Local Failures     |
| :---------------------------------- | :--------------------: | :---------------------: | :-------------------: | :---------------------------: |
| **Heuristic Baseline (Approach D)** |   163 / 164 (99.4%)    |     1 / 164 (0.6%)      |   112 / 164 (68.3%)   |     52 failed local runs      |
| **ML Adaptive Router (Approach E)** | **112 / 164 (68.3%)**  |  **52 / 164 (31.7%)**   | **95 / 112 (84.8%)**  | **Only 17 failed local runs** |

<p align="center">
  <img src="assets/accuracy_comparison.png" width="49%" alt="Local Pass@1 Accuracy Comparison" />
  <img src="assets/routing_distribution.png" width="49%" alt="HumanEval Routing Distribution" />
</p>

</details>

### 4. Polyglot Adaptive Router (276 Tasks, 8 Languages)

Hybrid feature matrix (`TF-IDF (1,2)-grams + Categorical Language/Category One-Hot Encoding`) evaluated with stratified 80/20 split across Python, JavaScript/TypeScript, Java, Go, SQL, Rust, and C++:

| Metric                       |       Score       | Interpretation                                        |
| :--------------------------- | :---------------: | :---------------------------------------------------- |
| **Accuracy**                 |     **78.6%**     | Overall correct routing decisions across unseen tasks |
| **Precision (Local Class)**  |     **80.5%**     | >80% accuracy when router selects Local SLM           |
| **Recall (Local Retention)** |     **89.2%**     | Retains ~90% of edge-solvable tasks at $0             |
| **F1-Score / ROC-AUC**       | **84.6% / 0.829** | Strong discriminative separation of task complexity   |
| **5-Fold Cross-Validation**  | **76.8% (±3.0%)** | Stable out-of-fold generalization                     |

### 5. Out-of-Distribution Generalization — Google MBPP (50 Tasks)

Evaluated **zero-shot** (no MBPP retraining) on 50 unseen sanitized Google MBPP tasks (`MBPP/11`–`MBPP/102`, cold cache):

| Metric                |        Result        | Observation                                                           |
| :-------------------- | :------------------: | :-------------------------------------------------------------------- |
| **Local SLM Offload** | **50 / 50 (100.0%)** | Short utility prompts solved at `$0` API cost                         |
| **Zero-Shot Pass@1**  | **34 / 50 (68.0%)**  | Matches HumanEval 68.3% baseline (0.3% variance), 0 AST syntax errors |

---

## 🎯 Honest Scope: When to Use & When Not to Use

### ✅ Ideal Use Cases

- **Single-turn code generation & boilerplate** (FastAPI routes, Pydantic models, SQL queries, React hooks, regex helpers).
- **Unit test generation & local refactoring** where fast, private, zero-cost edge inference shines.
- **Cost-sensitive developer teams & solo builders** looking to cut frontier LLM API bills by 60–75%.
- **Offline/local-first prototyping** with automatic cloud fallback when complexity spikes.

### ⚠️ Current Limitations (When Not to Use)

- **Streaming Mode (`stream=True`) Bypasses Post-AST Retry:** To preserve instant Time-to-First-Token (TTFT) in IDEs, streaming requests are routed upfront by the Adaptive Brain rather than buffered for post-generation AST retries (AST validation-gated escalation runs on `stream=False`).
- **Heavy Multi-Step Agent Tool Loops:** Small 1.5B local models are unreliable on complex JSON tool-calling schemas; payloads containing `tools` or `tool_choice` are automatically pre-routed straight to Cloud.
- **Structural Validation Scope (TS / JSX / Non-Python):** Full AST parsing runs for Python (`ast`), and `node --check` runs for plain JavaScript. TypeScript, JSX/TSX, Go, Rust, Java, and C++ currently use structural delimiter/comment/string balance checks (`{}`, `()`, `[]`) rather than a full compiler parser—so syntax errors with balanced brackets (e.g., `const x: = ;;;`) or plain prose can pass, JS regex literals containing unmatched brackets (e.g., `/[(]/`) can trigger false positives, and lines with two unquoted apostrophes in JSX prose are not handled.
- **Embedding Input Truncation:** `all-MiniLM-L6-v2` truncates long inputs beyond its token window (~256 wordpieces), so very long prompts sharing an identical prefix could collide in the semantic cache.
- **Execution Sandbox Scope:** Multi-language validation (`JS/TS`, `Go`, `Java`, `Rust`, `C++`, `SQL`) performs fast syntax/structural validation, while isolated unit-test _execution_ sandboxing currently targets Python workloads.
- **Escalation Latency Overhead:** On non-streaming requests where local AST validation fails and escalates, total latency equals `Local Latency + Validation (<1ms) + Cloud Latency`.

---

## 📁 Project Structure

```text
autoroute-ai/
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions CI (Pytest + Docker build verification)
├── assets/
│   ├── accuracy_comparison.png      # HumanEval Pass@1 baseline vs ML router plot
│   ├── dashboard.png                # Real-time TOKENTOP-style TUI Observability Dashboard
│   ├── dashboard_hd.gif             # Animated live TUI dashboard demo (v0.4.0)
│   └── routing_distribution.png     # Task routing distribution pie chart
├── benchmarks/
│   ├── calibrate_realworld.py       # 120-prompt real-world threshold calibration harness
│   ├── loader.py                    # Hugging Face dataset loader (HumanEval & MBPP)
│   ├── plot_results.py              # 300 DPI publication chart generator
│   ├── runner.py                    # Automated HumanEval evaluation & sandbox harness
│   └── runner_mbpp.py               # Automated Google MBPP OOD benchmark runner
├── cli/
│   ├── chat.py                      # Interactive terminal chat client (`autoroute chat`)
│   ├── dashboard.py                 # Live TOKENTOP/Wukong TUI Dashboard (`autoroute top`)
│   └── doctor.py                    # System diagnostics CLI (`autoroute doctor`)
├── data/
│   ├── generate_polyglot_dataset.py # Multi-language synthetic benchmark generator
│   ├── generate_realworld_eval.py   # 120-prompt real-world IDE evaluation generator
│   └── realworld_eval.jsonl         # Curated 120-prompt real-world IDE eval dataset
├── models/
│   ├── router.joblib                # Hybrid multimodal ML router (TF-IDF + One-Hot LogReg)
│   └── router_python_v1.joblib      # Preserved v1 Python-only baseline model
├── src/autoroute/
│   ├── cli.py                       # Unified cross-platform CLI entrypoint (`autoroute`)
│   ├── api/
│   │   ├── app.py                   # FastAPI gateway, SSE streaming, adaptive routing & fallback
│   │   └── schemas.py               # OpenAI-compatible Pydantic schemas (incl. tools/multimodal)
│   ├── cache/
│   │   └── semantic_cache.py        # LRU-cached embeddings, SQLite WAL cache & failure memory
│   ├── core/
│   │   ├── config.py                # Unified ENV > .env > autoroute.yaml settings loader
│   │   └── logger.py                # Async JSONL telemetry with decision reasons & ROI tracking
│   ├── providers/
│   │   ├── ollama_client.py         # Async local Ollama client (sync, streaming & semaphore pooling)
│   │   └── openai_client.py         # Model-agnostic cloud client (sync & raw tool_calls SSE passthrough)
│   ├── router/
│   │   ├── adaptive_brain.py        # 3-Layer Online SGD + Canary Bandit + Failure Memory brain
│   │   ├── heuristics.py            # Rule-based baseline router (Approach D)
│   │   ├── ml_router.py             # Offline hybrid ML probability router (Approach E)
│   │   └── train.py                 # Stratified multimodal training & evaluation pipeline
│   └── validation/
│       ├── ast_checker.py           # Python AST syntax & declaration validator
│       ├── detector.py              # Polyglot language detector & code block extractor
│       ├── polyglot.py              # Universal syntax validator (Python, JS/TS, Go, Java, Rust)
│       └── sandbox.py               # Timeout-enforced isolated Python execution sandbox
├── tests/
│   ├── test_adaptive_brain.py       # Unit tests for online SGD learning & failure bypass
│   ├── test_health.py               # Gateway health endpoint tests
│   ├── test_polyglot.py             # Polyglot syntax validation tests
│   ├── test_shadow_audit.py         # Async shadow audit sampling & over-escalation tests
│   └── test_validation.py           # AST syntax & sandbox execution tests
├── autoroute.yaml                   # Unified human-readable gateway configuration
├── CONTRIBUTING.md                  # Contributor guidelines & development workflow
├── Dockerfile                       # Slim CPU-PyTorch production container (805 MB content)
├── docker-compose.yml               # One-command gateway deployment bridged to host Ollama
├── LICENSE                          # MIT Open Source License
├── pyproject.toml                   # PEP 621 package metadata, dependencies & CLI scripts
└── README.md                        # Project documentation, quickstart & benchmarks
```

---

## 🧪 Running Tests & Benchmarks

```bash
# Run unit & adaptive brain test suite
pytest -v tests/

# Run 120-prompt real-world threshold calibration
python benchmarks/calibrate_realworld.py --breakdown

# Re-train the offline hybrid ML router
python src/autoroute/router/train.py
```

---

## 📜 Prior Work & References

- _FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance_ (Chen et al., 2023)
- _RouteLLM: Learning to Route LLMs with Preference Data_ (Ong et al., LMSYS, 2024)
- _Evaluating Large Language Models Trained on Code_ (HumanEval, Chen et al., 2021)

---

## 👤 Author

**Nadun Algoda** - Full-Stack Developer

[Portfolio](https://nadunalgoda.com) · [GitHub](https://github.com/nadunmA) · [LinkedIn](https://www.linkedin.com/in/nadun-algoda)
