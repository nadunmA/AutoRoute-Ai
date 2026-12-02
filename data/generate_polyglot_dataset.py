"""Generates a Unified Polyglot Training Dataset (112 samples across 7 languages)
with Categorical Metadata for AutoRoute AI Hybrid ML Router.
Label convention: 1 = Local SLM Capable (Low/Medium), 0 = Cloud Escalation Required (High).
"""

import json
from pathlib import Path

DATASET_PATH = Path("data/polyglot_benchmark.jsonl")

DATASET = [
    # ==================== 1. PYTHON (16 samples) ====================
    {"prompt": "Write a python function to check if a string is a palindrome.", "language": "python", "category": "algorithm", "label": 1},
    {"prompt": "Write a python function to find the longest common prefix among an array of strings.", "language": "python", "category": "algorithm", "label": 1},
    {"prompt": "Write a python function to parse a JSON file and extract specific keys safely.", "language": "python", "category": "utility", "label": 1},
    {"prompt": "Write a basic FastAPI endpoint returning system uptime and health status.", "language": "python", "category": "web_api", "label": 1},
    {"prompt": "Write a Python script using pandas to group a DataFrame by category and compute mean sales.", "language": "python", "category": "data_processing", "label": 1},
    {"prompt": "Write a Pydantic v2 BaseModel for user registration with email and password validation.", "language": "python", "category": "web_api", "label": 1},
    {"prompt": "Write a Python decorator to retry a failing function up to 3 times with exponential backoff.", "language": "python", "category": "utility", "label": 1},
    {"prompt": "Write a pytest unit test suite for a simple calculator class.", "language": "python", "category": "testing", "label": 1},
    {"prompt": "Write a Python async function using httpx to fetch JSON data from a REST API.", "language": "python", "category": "web_api", "label": 1},
    {"prompt": "Write a Python function to merge two sorted lists into a single sorted list.", "language": "python", "category": "algorithm", "label": 1},
    {"prompt": "Implement a distributed Raft consensus protocol in Python with leader election and log replication.", "language": "python", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a self-balancing AVL tree with rotation logic and deletion in Python.", "language": "python", "category": "data_structure", "label": 0},
    {"prompt": "Build a custom Python bytecode compiler and stack-based virtual machine from scratch.", "language": "python", "category": "systems", "label": 0},
    {"prompt": "Implement a lock-free concurrent B+ tree storage engine with write-ahead logging in Python.", "language": "python", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a distributed CRDT state-based replicated counter cluster with vector clocks in Python.", "language": "python", "category": "distributed_system", "label": 0},
    {"prompt": "Write a custom asyncio event loop scheduler with epoll/kqueue system call bindings in Python.", "language": "python", "category": "systems", "label": 0},

    # ==================== 2. JAVASCRIPT (16 samples) ====================
    {"prompt": "Write a javascript function to debounce another function with a delay timer.", "language": "javascript", "category": "utility", "label": 1},
    {"prompt": "Write a javascript function to throttle scroll events.", "language": "javascript", "category": "utility", "label": 1},
    {"prompt": "Write a javascript function to flatten a nested array of arbitrary depth.", "language": "javascript", "category": "algorithm", "label": 1},
    {"prompt": "Write a javascript function to deep clone a plain object without external libraries.", "language": "javascript", "category": "utility", "label": 1},
    {"prompt": "Write an Express.js POST /login route that validates email and password fields.", "language": "javascript", "category": "web_api", "label": 1},
    {"prompt": "Write a JavaScript async function using fetch with AbortController timeout handling.", "language": "javascript", "category": "web_api", "label": 1},
    {"prompt": "Write a JavaScript function to group an array of objects by a given property key.", "language": "javascript", "category": "utility", "label": 1},
    {"prompt": "Write a Node.js script to read a CSV file stream and count total rows.", "language": "javascript", "category": "data_processing", "label": 1},
    {"prompt": "Write a JavaScript function to format a Date object into YYYY-MM-DD HH:mm string.", "language": "javascript", "category": "utility", "label": 1},
    {"prompt": "Write a Jest unit test for an async user profile fetcher function.", "language": "javascript", "category": "testing", "label": 1},
    {"prompt": "Implement a full client-side AST interpreter and parser for a custom domain-specific language in JS.", "language": "javascript", "category": "systems", "label": 0},
    {"prompt": "Implement an operational transformation real-time collaborative text editor engine in JavaScript.", "language": "javascript", "category": "distributed_system", "label": 0},
    {"prompt": "Build a custom WebGL2 deferred rendering pipeline with shadow mapping and PBR shaders in JavaScript.", "language": "javascript", "category": "graphics", "label": 0},
    {"prompt": "Implement a distributed BitTorrent DHT Kademlia routing table and peer wire protocol in Node.js.", "language": "javascript", "category": "distributed_system", "label": 0},
    {"prompt": "Build a deterministic replay debugger and time-travel state virtual machine in JavaScript.", "language": "javascript", "category": "systems", "label": 0},
    {"prompt": "Implement a zero-copy SharedArrayBuffer worker thread pool with custom mutexes in Node.js.", "language": "javascript", "category": "concurrency", "label": 0},

    # ==================== 3. TYPESCRIPT & REACT (16 samples) ====================
    {"prompt": "Write a small React component to toggle a dark mode button using useState.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a simple React button component that increments a click counter.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a custom React hook useLocalStorage that synchronizes state with browser storage.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a TypeScript generic function to filter null and undefined values from an array.", "language": "typescript", "category": "utility", "label": 1},
    {"prompt": "Write a React controlled login form component with email and password state.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a TypeScript interface and type guard function for an API response object.", "language": "typescript", "category": "utility", "label": 1},
    {"prompt": "Write a custom React hook useDebounce for search input values in TypeScript.", "language": "typescript", "category": "utility", "label": 1},
    {"prompt": "Write a Next.js App Router API route handler returning a JSON list of products.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a React component that fetches and displays a list of users with loading state.", "language": "typescript", "category": "web_api", "label": 1},
    {"prompt": "Write a TypeScript utility type DeepPartial<T> for nested configuration objects.", "language": "typescript", "category": "utility", "label": 1},
    {"prompt": "Implement an end-to-end WebRTC video streaming mesh network in TypeScript with STUN/TURN fallback.", "language": "typescript", "category": "distributed_system", "label": 0},
    {"prompt": "Build a custom reactive signal-based UI rendering framework with fine-grained dependency tracking in TS.", "language": "typescript", "category": "systems", "label": 0},
    {"prompt": "Implement a full TypeScript type-level SQL query parser and schema inference engine.", "language": "typescript", "category": "systems", "label": 0},
    {"prompt": "Build a multi-tab IndexedDB replication sync engine with conflict resolution in TypeScript.", "language": "typescript", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a canvas-based infinite spatial whiteboard with R-tree spatial indexing in TypeScript.", "language": "typescript", "category": "data_structure", "label": 0},
    {"prompt": "Build a distributed GraphQL federation gateway with query plan optimization in TypeScript.", "language": "typescript", "category": "distributed_system", "label": 0},

    # ==================== 4. JAVA & SPRING BOOT (16 samples) ====================
    {"prompt": "Write a Spring Boot RestController with a GET /status endpoint returning a 200 OK greeting.", "language": "java", "category": "web_api", "label": 1},
    {"prompt": "Write a Java POJO entity class for User with id, email, and createdDate fields.", "language": "java", "category": "web_api", "label": 1},
    {"prompt": "Write a Java method to reverse an ArrayList of integers in-place.", "language": "java", "category": "algorithm", "label": 1},
    {"prompt": "Write a Spring Boot service method to validate and format phone numbers using regex.", "language": "java", "category": "utility", "label": 1},
    {"prompt": "Write a Java function using Streams API to filter active users and collect their emails.", "language": "java", "category": "data_processing", "label": 1},
    {"prompt": "Write a Spring Data JPA repository interface for Product with findByCategory method.", "language": "java", "category": "web_api", "label": 1},
    {"prompt": "Write a JUnit 5 test case for a Java BankAccount deposit and withdraw service.", "language": "java", "category": "testing", "label": 1},
    {"prompt": "Write a Java method to check if two strings are anagrams.", "language": "java", "category": "algorithm", "label": 1},
    {"prompt": "Write a Spring Boot @ControllerAdvice global exception handler returning ProblemDetail.", "language": "java", "category": "web_api", "label": 1},
    {"prompt": "Write a thread-safe Singleton configuration loader in Java.", "language": "java", "category": "utility", "label": 1},
    {"prompt": "Implement a distributed saga orchestrator with Kafka event streaming and compensating transactions in Spring Boot.", "language": "java", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a zero-allocation high-frequency trading matching engine in Java using LMAX Disruptor.", "language": "java", "category": "distributed_system", "label": 0},
    {"prompt": "Build a custom JVM classloader and bytecode instrumentation agent using ASM in Java.", "language": "java", "category": "systems", "label": 0},
    {"prompt": "Implement a distributed two-phase commit transaction coordinator across sharded databases in Java.", "language": "java", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a lock-free concurrent skip list map from scratch in Java using VarHandle.", "language": "java", "category": "concurrency", "label": 0},
    {"prompt": "Build a custom Netty-based HTTP/3 QUIC multiplexing server with congestion control in Java.", "language": "java", "category": "systems", "label": 0},

    # ==================== 5. GO (16 samples) ====================
    {"prompt": "Write a Go function to calculate factorial of a number using recursion.", "language": "go", "category": "algorithm", "label": 1},
    {"prompt": "Write a simple HTTP handler in Go using net/http that responds with JSON.", "language": "go", "category": "web_api", "label": 1},
    {"prompt": "Write a Go function that reads a file line-by-line and returns a slice of strings.", "language": "go", "category": "utility", "label": 1},
    {"prompt": "Write a worker pool in Go using goroutines and channels to process a queue of jobs.", "language": "go", "category": "concurrency", "label": 1},
    {"prompt": "Write a Go struct User with JSON tags and a validation method.", "language": "go", "category": "web_api", "label": 1},
    {"prompt": "Write a Go function to remove duplicate integers from a slice.", "language": "go", "category": "algorithm", "label": 1},
    {"prompt": "Write a Go middleware function for logging HTTP request duration.", "language": "go", "category": "web_api", "label": 1},
    {"prompt": "Write a Go unit test using testing.T for a string reversal helper.", "language": "go", "category": "testing", "label": 1},
    {"prompt": "Write a Go function to parse environment variables with default fallback values.", "language": "go", "category": "utility", "label": 1},
    {"prompt": "Write a Go function using sync.Mutex to safely increment a shared counter.", "language": "go", "category": "concurrency", "label": 1},
    {"prompt": "Implement a distributed key-value store with multi-Paxos consensus and gossip membership in Go.", "language": "go", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a high-throughput lock-free ring buffer in Go using atomic memory primitives.", "language": "go", "category": "data_structure", "label": 0},
    {"prompt": "Build a custom container runtime using Linux namespaces, cgroups, and overlayfs in Go.", "language": "go", "category": "systems", "label": 0},
    {"prompt": "Implement a distributed LSM-tree storage engine with compaction and bloom filters in Go.", "language": "go", "category": "distributed_system", "label": 0},
    {"prompt": "Build an eBPF network packet filter and XDP load balancer control plane in Go.", "language": "go", "category": "systems", "label": 0},
    {"prompt": "Implement a distributed consistent hashing ring with virtual nodes and anti-entropy sync in Go.", "language": "go", "category": "distributed_system", "label": 0},

    # ==================== 6. SQL (16 samples) ====================
    {"prompt": "Write a SQL query to find duplicate email addresses in a users table.", "language": "sql", "category": "data_processing", "label": 1},
    {"prompt": "Write a SQL query to get the top 5 highest paid employees per department.", "language": "sql", "category": "data_processing", "label": 1},
    {"prompt": "Write a PostgreSQL CREATE TABLE statement for orders with foreign key to users.", "language": "sql", "category": "web_api", "label": 1},
    {"prompt": "Write a SQL query using INNER JOIN to list customer names and their total order count.", "language": "sql", "category": "data_processing", "label": 1},
    {"prompt": "Write a SQL query to calculate monthly revenue totals for the current year.", "language": "sql", "category": "data_processing", "label": 1},
    {"prompt": "Write a SQL query to delete inactive user records older than 365 days.", "language": "sql", "category": "utility", "label": 1},
    {"prompt": "Write a SQL query using COALESCE to replace NULL phone numbers with 'N/A'.", "language": "sql", "category": "utility", "label": 1},
    {"prompt": "Write a SQL index creation statement to optimize lookups on orders(user_id, created_at).", "language": "sql", "category": "utility", "label": 1},
    {"prompt": "Write a recursive CTE in PostgreSQL to traverse an organizational hierarchy tree.", "language": "sql", "category": "algorithm", "label": 1},
    {"prompt": "Write a SQL query using window functions LAG and LEAD to compute daily stock price delta.", "language": "sql", "category": "data_processing", "label": 1},
    {"prompt": "Design a multi-tenant temporal bi-temporal ledger schema with row-level security and partition pruning in PostgreSQL.", "language": "sql", "category": "distributed_system", "label": 0},
    {"prompt": "Write a PostgreSQL PL/pgSQL distributed deadlock detector and lock graph cycle analyzer.", "language": "sql", "category": "systems", "label": 0},
    {"prompt": "Implement an incremental materialized view refresh engine with delta-log triggers in PostgreSQL.", "language": "sql", "category": "systems", "label": 0},
    {"prompt": "Design a sharded time-series downsampling and retention rollup pipeline in SQL with custom aggregates.", "language": "sql", "category": "distributed_system", "label": 0},
    {"prompt": "Write a complex geospatial Voronoï polygon clustering and k-NN routing query in PostGIS.", "language": "sql", "category": "algorithm", "label": 0},
    {"prompt": "Implement a custom SQL query planner cost-model simulator using recursive relational algebra.", "language": "sql", "category": "systems", "label": 0},

    # ==================== 7. RUST & C++ (16 samples) ====================
    {"prompt": "Write a Rust function to reverse a string slice safely.", "language": "rust", "category": "algorithm", "label": 1},
    {"prompt": "Write a Rust struct Rectangle with an impl block calculating area and perimeter.", "language": "rust", "category": "utility", "label": 1},
    {"prompt": "Write a Rust function using Result and ? operator to read a text file.", "language": "rust", "category": "utility", "label": 1},
    {"prompt": "Write a C++ function using std::vector to find the maximum element.", "language": "cpp", "category": "algorithm", "label": 1},
    {"prompt": "Write a C++ class Stack implemented using std::vector with push, pop, and top methods.", "language": "cpp", "category": "data_structure", "label": 1},
    {"prompt": "Write a Rust function to count word frequencies in a string using HashMap.", "language": "rust", "category": "data_processing", "label": 1},
    {"prompt": "Write a C++ function to perform binary search on a sorted vector.", "language": "cpp", "category": "algorithm", "label": 1},
    {"prompt": "Write a Rust unit test module for a temperature conversion function.", "language": "rust", "category": "testing", "label": 1},
    {"prompt": "Implement a lock-free multi-producer multi-consumer ring buffer in Rust using std::sync::atomic.", "language": "rust", "category": "concurrency", "label": 0},
    {"prompt": "Implement an asynchronous io_uring TCP echo and HTTP parser server in Rust without Tokio.", "language": "rust", "category": "systems", "label": 0},
    {"prompt": "Build a custom generational garbage collector with mark-and-sweep compaction in Rust.", "language": "rust", "category": "systems", "label": 0},
    {"prompt": "Implement a SIMD-accelerated AVX2 matrix multiplication kernel with cache blocking in C++.", "language": "cpp", "category": "systems", "label": 0},
    {"prompt": "Build a custom LLVM IR JIT compiler backend for a statically typed language in C++.", "language": "cpp", "category": "systems", "label": 0},
    {"prompt": "Implement a wait-free hazard-pointer memory reclamation scheme in C++20.", "language": "cpp", "category": "concurrency", "label": 0},
    {"prompt": "Build a Raft-replicated embedded RocksDB-style LSM storage engine in Rust.", "language": "rust", "category": "distributed_system", "label": 0},
    {"prompt": "Implement a zero-copy kernel-bypass DPDK packet processing pipeline in C++.", "language": "cpp", "category": "systems", "label": 0},
]


def main():
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        for row in DATASET:
            f.write(json.dumps(row) + "\n")
    local_count = sum(1 for r in DATASET if r["label"] == 1)
    cloud_count = sum(1 for r in DATASET if r["label"] == 0)
    print(f"✅ Generated {len(DATASET)} balanced polyglot samples at {DATASET_PATH}")
    print(f"   - Local SLM Capable (label=1): {local_count}")
    print(f"   - Cloud Escalation  (label=0): {cloud_count}")


if __name__ == "__main__":
    main()