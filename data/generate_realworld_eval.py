"""Generates a curated 120-prompt Real-World Coding Evaluation Set (`data/realworld_eval.jsonl`).

Covers 5 practical IDE engineering categories beyond synthetic HumanEval/MBPP puzzles:
1. boilerplate   (24 prompts) - REST endpoints, Pydantic schemas, SQL queries, utility helpers
2. unit_tests    (24 prompts) - Pytest, Jest, Go tests, mocking & edge cases
3. refactoring   (24 prompts) - Async migration, typing, clean patterns, performance refactors
4. debugging     (24 prompts) - Bug fixes, race conditions, N+1 queries, memory leaks
5. architecture  (24 prompts) - Distributed systems, sagas, RBAC, zero-downtime migrations
"""

import json
from pathlib import Path

OUTPUT_PATH = Path("data/realworld_eval.jsonl")


def build_realworld_dataset():
    prompts = []

    # 1. BOILERPLATE (24 prompts — mostly edge-solvable local utilities & CRUD)
    boilerplate = [
        ("python", "local", "Write a FastAPI GET endpoint /users/{user_id} returning a Pydantic UserResponse model."),
        ("python", "local", "Create a Pydantic v2 BaseSettings class that reads DATABASE_URL and REDIS_URL from .env."),
        ("python", "local", "Write a Python helper function to safely parse ISO-8601 timestamps into UTC datetime objects."),
        ("python", "local", "Write a Python function to chunk a list into batches of size n using a generator."),
        ("python", "local", "Create a Python decorator that logs the execution time of any function in milliseconds."),
        ("python", "local", "Write a Python script using pathlib to recursively find all .jsonl files modified in the last 24 hours."),
        ("sql", "local", "Write a PostgreSQL query to get the top 10 customers by total order amount in the last 30 days."),
        ("sql", "local", "Write a SQL CREATE TABLE statement for an audit_logs table with UUID primary key and JSONB payload."),
        ("sql", "local", "Write a SQL query to find duplicate email addresses in a users table and show their counts."),
        ("sql", "local", "Write a PostgreSQL query using COALESCE to replace NULL phone numbers with 'N/A'."),
        ("javascript", "local", "Write a JavaScript debounce utility function with a configurable delay in milliseconds."),
        ("javascript", "local", "Write an Express.js middleware that logs HTTP method, URL, and response duration."),
        ("typescript", "local", "Create a TypeScript generic ApiResponse<T> interface with data, error, and statusCode fields."),
        ("typescript", "local", "Write a React custom hook useLocalStorage<T> that syncs state with window.localStorage."),
        ("typescript", "local", "Write a TypeScript function to deep-clone a plain JSON object safely without external libraries."),
        ("go", "local", "Write a Go HTTP handler that responds with JSON {\"status\": \"ok\"} and HTTP 200."),
        ("go", "local", "Write a Go function to read an environment variable with a default fallback value."),
        ("java", "local", "Write a Spring Boot @RestController health endpoint returning a Map with status UP."),
        ("java", "local", "Write a Java utility method to mask an API key leaving only the first 4 and last 4 characters."),
        ("rust", "local", "Write a Rust function to read a UTF-8 text file and return the number of non-empty lines."),
        ("python", "local", "Write a Python function to flatten a nested dictionary into dot-separated keys."),
        ("typescript", "local", "Write a Zod schema in TypeScript to validate a user signup payload with email and strong password."),
        ("sql", "cloud", "Write a recursive PostgreSQL CTE to traverse an arbitrary-depth org-chart hierarchy while detecting cycles."),
        ("python", "cloud", "Implement a production-grade FastAPI OAuth2 PKCE + rotating refresh token middleware with Redis revocation."),
    ]

    # 2. UNIT TESTS (24 prompts — mix of local standard tests & complex mocking)
    unit_tests = [
        ("python", "local", "Write pytest unit tests for a calculate_discount(price, pct) function covering 0%, 100%, and negative inputs."),
        ("python", "local", "Write a pytest parametrized test for an email validation regex with 5 valid and 5 invalid cases."),
        ("python", "local", "Write pytest tests for a FastAPI /health endpoint using TestClient."),
        ("python", "local", "Write a pytest fixture using tmp_path to test a CSV file parser function."),
        ("python", "local", "Write unit tests for a Python LRU cache class checking eviction order and capacity limits."),
        ("python", "local", "Write a pytest test using unittest.mock.patch to mock httpx.get returning HTTP 503."),
        ("javascript", "local", "Write Jest unit tests for a formatCurrency(amount, currency) helper function."),
        ("typescript", "local", "Write Vitest tests for a parseQueryString utility handling arrays and URL-encoded values."),
        ("typescript", "local", "Write React Testing Library tests for a LoginForm component verifying submit button disabled state."),
        ("go", "local", "Write Go table-driven unit tests for a ReverseString(s string) function including Unicode characters."),
        ("go", "local", "Write a Go httptest unit test verifying that a JSON API handler returns 400 on malformed body."),
        ("java", "local", "Write JUnit 5 tests for a PasswordValidator class checking length and special character rules."),
        ("rust", "local", "Write Rust #[cfg(test)] unit tests for a binary_search function covering empty and single-element slices."),
        ("python", "local", "Write pytest-asyncio tests for an async retry decorator that succeeds on the third attempt."),
        ("python", "local", "Write unit tests for a slugify(text) function handling punctuation, spaces, and uppercase letters."),
        ("typescript", "local", "Write Jest tests verifying a rate-limiter middleware returns HTTP 429 after exceeding max requests."),
        ("python", "cloud", "Write comprehensive property-based Hypothesis tests for a CRDT G-Counter merge invariant across concurrent replicas."),
        ("python", "cloud", "Design an integration test harness with Testcontainers (PostgreSQL + Redis) verifying distributed transaction rollback."),
        ("typescript", "cloud", "Write Playwright end-to-end tests with network interception simulating flaky WebSocket reconnects and auth token expiry."),
        ("go", "cloud", "Write Go race-detector stress tests (-race) proving deadlock freedom in a sharded concurrent map."),
        ("java", "cloud", "Write Spring Boot Testcontainers integration tests verifying Kafka consumer idempotency and dead-letter queue routing."),
        ("rust", "cloud", "Write Tokio async fuzz tests validating backpressure and graceful shutdown under 10,000 concurrent TCP streams."),
        ("python", "cloud", "Write contract tests using Pact between an order microservice and an async payment webhook consumer."),
        ("sql", "cloud", "Write pgTAP database unit tests validating row-level security policies across multi-tenant roles."),
    ]

    # 3. REFACTORING (24 prompts — local cleanups vs complex architectural refactors)
    refactoring = [
        ("python", "local", "Refactor a nested if-else chain into a clean dictionary dispatch table in Python."),
        ("python", "local", "Convert a Python function using manual open/close file handling to use a context manager."),
        ("python", "local", "Add complete Python 3.12 type annotations and Google-style docstrings to a data loader utility."),
        ("python", "local", "Refactor a for-loop building a filtered list of squares into a readable list comprehension."),
        ("python", "local", "Convert a synchronous requests.get loop into async httpx.AsyncClient calls with asyncio.gather."),
        ("javascript", "local", "Refactor nested Promise .then() callbacks into clean async/await with try/catch."),
        ("typescript", "local", "Refactor a JavaScript config parser to strict TypeScript with discriminated union types."),
        ("typescript", "local", "Extract repeated fetch error handling in a React component into a reusable helper function."),
        ("go", "local", "Refactor a Go function returning raw strings on error to use wrapped sentinel errors with fmt.Errorf."),
        ("java", "local", "Refactor a verbose Java 8 loop filtering and grouping users by role into Java Stream API."),
        ("sql", "local", "Refactor a correlated subquery into an equivalent LEFT JOIN with GROUP BY for clarity."),
        ("python", "local", "Replace mutable default list arguments in a Python class constructor with field(default_factory=list)."),
        ("python", "local", "Extract magic numbers in a retry function into named module-level constants."),
        ("typescript", "local", "Convert a class-based React component with componentDidMount into a functional component with useEffect."),
        ("python", "cloud", "Refactor a tightly coupled monolithic Django billing service into hexagonal architecture with port/adapter interfaces."),
        ("python", "cloud", "Migrate a synchronous SQLAlchemy 1.4 codebase with lazy-loaded relationships to async SQLAlchemy 2.0 avoiding MissingGreenlet errors."),
        ("typescript", "cloud", "Refactor a 2,000-line Redux monolith into normalized RTK Query slices with optimistic cache updates and rollback."),
        ("go", "cloud", "Refactor a blocking Go worker pool into a context-cancellable bounded pipeline with structured error propagation and backpressure."),
        ("java", "cloud", "Refactor legacy synchronized lock-heavy Java cache service into lock-free ConcurrentHashMap with CompletableFuture stampede protection."),
        ("rust", "cloud", "Refactor a Rust parser from clone-heavy String allocations into zero-copy lifetime-annotated &'a str slices."),
        ("sql", "cloud", "Refactor a slow multi-join reporting query into an incrementally refreshed materialized view with partial composite indexes."),
        ("python", "cloud", "Decouple a synchronous webhook processor into an outbox-pattern event publisher guaranteeing at-least-once delivery."),
        ("typescript", "cloud", "Refactor a Node.js GraphQL resolver tree to eliminate N+1 database queries using per-request DataLoader batching."),
        ("go", "cloud", "Refactor a single-tenant Go SaaS backend to support multi-tenant context propagation and isolated DB connection pools."),
    ]

    # 4. DEBUGGING (24 prompts — simple bugs local, deep concurrency/distributed bugs cloud)
    debugging = [
        ("python", "local", "Fix a Python KeyError when accessing optional nested keys in a JSON response dictionary."),
        ("python", "local", "Fix an off-by-one IndexError in a Python sliding window loop over a list."),
        ("python", "local", "Fix a TypeError: Object of type datetime is not JSON serializable in a FastAPI response."),
        ("python", "local", "Fix a Python UnicodeDecodeError when reading a Windows-1252 CSV file."),
        ("javascript", "local", "Fix a JavaScript bug where Array.prototype.sort() sorts numbers [10, 2, 1] lexicographically."),
        ("typescript", "local", "Fix a React infinite re-render loop caused by passing a newly created object literal in useEffect dependencies."),
        ("sql", "local", "Fix a SQL query where COUNT(*) returns 1 instead of 0 for groups with no matching LEFT JOIN rows."),
        ("go", "local", "Fix a Go loop variable capture bug when spawning goroutines inside a for-range loop."),
        ("python", "local", "Fix a FastAPI CORS error blocking frontend requests from http://localhost:3000."),
        ("python", "local", "Fix a Python circular import error between models.py and services.py."),
        ("python", "cloud", "Diagnose and fix an intermittent SQLite 'database is locked' error under 50 concurrent FastAPI background tasks."),
        ("python", "cloud", "Debug a subtle Python asyncio deadlock caused by mixing threading.Lock with an awaited coroutine inside the event loop."),
        ("python", "cloud", "Diagnose a memory leak in a long-running PyTorch/SentenceTransformers FastAPI worker where RSS grows on every inference."),
        ("typescript", "cloud", "Debug a race condition in a Next.js Server Action where rapid double-clicks create duplicate Stripe payment intents."),
        ("sql", "cloud", "Diagnose and fix a PostgreSQL deadlock between two concurrent UPDATE transactions locking rows in opposite order."),
        ("go", "cloud", "Debug a goroutine leak where unbuffered channel sends block forever when downstream HTTP clients disconnect early."),
        ("java", "cloud", "Diagnose a JVM OutOfMemoryError (Metaspace) caused by dynamic proxy class generation in a Spring Boot microservice."),
        ("rust", "cloud", "Fix a Rust async Send bound compiler error when holding a std::sync::MutexGuard across an .await point."),
        ("python", "cloud", "Debug why a Scikit-learn Pipeline gives 0.99 train accuracy but 0.52 production accuracy due to target leakage before train/test split."),
        ("sql", "cloud", "Diagnose why a PostgreSQL index is ignored by the query planner on a 50M-row table with skewed status distribution."),
        ("typescript", "cloud", "Debug intermittent JWT 401 failures in a distributed cluster caused by clock skew and concurrent refresh-token rotation."),
        ("go", "cloud", "Debug a subtle slice aliasing data corruption bug when multiple goroutines append to a shared backing array."),
        ("python", "cloud", "Diagnose and fix event-loop starvation in FastAPI when CPU-bound Pandas/TF-IDF inference runs inside async def endpoints."),
        ("java", "cloud", "Debug a Kafka consumer rebalance storm caused by max.poll.interval.ms expiring during slow downstream DB writes."),
    ]

    # 5. ARCHITECTURE & COMPLEX SYSTEMS (24 prompts — all require frontier Cloud reasoning)
    architecture = [
        ("python", "cloud", "Design and implement a distributed token-bucket rate limiter using Redis Lua scripts to guarantee atomicity."),
        ("go", "cloud", "Implement the Raft consensus leader election and log replication state machine in Go."),
        ("rust", "cloud", "Design a lock-free MPSC ring buffer in Rust with acquire-release memory ordering guarantees."),
        ("python", "cloud", "Architect a multi-agent LangGraph workflow with human-in-the-loop checkpoints, retry policies, and state persistence."),
        ("sql", "cloud", "Design a zero-downtime expand-and-contract PostgreSQL migration strategy to split a 100M-row monolithic orders table."),
        ("java", "cloud", "Design an event-driven Saga orchestrator in Java with compensating transactions for cross-service checkout."),
        ("typescript", "cloud", "Architect a real-time collaborative text editor backend using Yjs CRDTs, WebSockets, and Redis pub/sub scaling."),
        ("python", "cloud", "Design an LLM evaluation pipeline measuring faithfulness, hallucination rate, and latency p95 across RAG chunking strategies."),
        ("go", "cloud", "Implement a consistent hashing ring with virtual nodes in Go for dynamic cache shard rebalancing."),
        ("python", "cloud", "Design a multi-tenant RBAC + ABAC authorization engine with hierarchical policy inheritance and sub-millisecond caching."),
        ("rust", "cloud", "Implement a write-ahead log (WAL) storage engine with CRC32 checksums and crash recovery replay in Rust."),
        ("typescript", "cloud", "Design a resilient webhook delivery system with exponential backoff, HMAC signature verification, and circuit breakers."),
        ("python", "cloud", "Architect a hybrid RAG retrieval engine combining BM25 lexical search, dense vector search, and Reciprocal Rank Fusion."),
        ("sql", "cloud", "Design a bi-temporal ledger schema in PostgreSQL guaranteeing strict double-entry accounting invariants under concurrency."),
        ("go", "cloud", "Design a custom Kubernetes operator reconciliation loop in Go with leader election and finalizer cleanup."),
        ("java", "cloud", "Design a high-throughput idempotent payment gateway in Java handling duplicate retries and partial network failures."),
        ("python", "cloud", "Implement an online contextual bandit router (LinUCB / Thompson Sampling) balancing LLM cost against quality rewards."),
        ("typescript", "cloud", "Design an end-to-end encrypted file sharing architecture with client-side key wrapping and presigned S3 multipart uploads."),
        ("rust", "cloud", "Implement a custom B+Tree disk-backed index page manager with latch crabbing concurrency control in Rust."),
        ("python", "cloud", "Architect a semantic caching layer with invalidation policies, tenant isolation, and vector drift monitoring."),
        ("go", "cloud", "Design a distributed job scheduler in Go with lease-based heartbeats, work stealing, and exactly-once execution semantics."),
        ("sql", "cloud", "Design a time-series partitioning and retention architecture in PostgreSQL/TimescaleDB for 1B telemetry events per day."),
        ("java", "cloud", "Architect a zero-trust microservice mesh with mTLS certificate rotation and fine-grained Envoy OPA policy checks."),
        ("python", "cloud", "Design a streaming SSE proxy architecture that performs speculative local inference with seamless cloud failover."),
    ]

    all_groups = [
        ("boilerplate", boilerplate),
        ("unit_tests", unit_tests),
        ("refactoring", refactoring),
        ("debugging", debugging),
        ("architecture", architecture),
    ]

    idx = 1
    for category, items in all_groups:
        for lang, expected_route, text in items:
            prompts.append(
                {
                    "id": f"RW-{idx:03d}",
                    "category": category,
                    "language": lang,
                    "expected_route": expected_route,  # ground truth: "local" or "cloud"
                    "prompt": text,
                }
            )
            idx += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for row in prompts:
            f.write(json.dumps(row) + "\n")

    local_cnt = sum(1 for p in prompts if p["expected_route"] == "local")
    cloud_cnt = len(prompts) - local_cnt
    print(f"Generated {len(prompts)} real-world prompts -> {OUTPUT_PATH} (Local: {local_cnt}, Cloud: {cloud_cnt})")


if __name__ == "__main__":
    build_realworld_dataset()