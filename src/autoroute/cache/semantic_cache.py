"""Semantic Caching & Episodic Failure Memory Engine for AutoRoute AI Gateway.

- Stores prompt vector embeddings in SQLite (WAL mode for concurrent access).
- Performs <1ms vectorized cosine similarity in memory for $0 cache hits.
- Maintains a model-scoped, bounded Episodic Failure Memory (`failure_patterns`)
  to pre-emptively bypass local SLM inference on prompts similar to past AST failures.
- Supports single-pass embedding vector reuse to avoid double CPU inference.
"""

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from functools import lru_cache

from autoroute.core.config import settings

logger = logging.getLogger("autoroute.cache")

MAX_CACHE_ENTRIES = 2000
MAX_FAILURE_MEMORY = 500


@dataclass
class CachedResult:
    response_content: str
    model_used: str
    similarity: float
    matched_prompt: str
    tokens_saved: int


class SemanticCache:
    """Thread-safe In-memory Vectorized Cache + Episodic Failure Memory with SQLite WAL persistence."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        model_name: Optional[str] = None,
        similarity_threshold: Optional[float] = None,
        local_model_tag: Optional[str] = None,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
        max_failure_memory: int = MAX_FAILURE_MEMORY,

    ):
        self.db_path = db_path or settings.CACHE_DB_PATH
        self.model_name = model_name or settings.CACHE_EMBEDDING_MODEL
        self.threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.CACHE_SIMILARITY_THRESHOLD
        )
        self.local_model_tag = local_model_tag or getattr(settings, "LOCAL_MODEL", "unknown")
        self.max_cache_entries = max_cache_entries
        self.max_failure_memory = max_failure_memory
        self.enabled = settings.ENABLE_SEMANTIC_CACHE
        self._encode_cached = lru_cache(maxsize=256)(self._encode_uncached)

        self._lock = threading.Lock()
        self._model: Optional[SentenceTransformer] = None

        # Semantic response cache (in-memory index)
        self.prompts: List[str] = []
        self.context_hashes: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.responses: List[str] = []
        self.models: List[str] = []
        self.tokens_saved: List[int] = []

        # Layer 3: Episodic Failure-Pattern Memory ("Amygdala Reflex")
        self.failure_prompts: List[str] = []
        self.failure_embeddings: Optional[np.ndarray] = None

        if self.enabled:
            self._init_db()
            self._load_cache_into_memory()
            self._load_failures_into_memory()

    def _connect(self) -> sqlite3.Connection:
        """Creates a SQLite connection configured with WAL mode for high concurrency."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def _encode_uncached(self, prompt: str) -> bytes:
        model = self._get_model()
        with torch.inference_mode():
            vec = model.encode(prompt, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32).tobytes()

    def encode_prompt(self, prompt: str) -> np.ndarray:
        """Encodes a prompt into an L2-normalized float32 vector (LRU cached)."""
        return np.frombuffer(self._encode_cached(prompt), dtype=np.float32)

    def warmup(self):
        """Pre-warms the embedding model into memory during server startup."""
        if self.enabled:
            self.encode_prompt("warmup")

    @staticmethod
    def compute_context_hash(messages: List[Dict[str, Any]]) -> str:
        """Computes a stable hash of system/history context outside the final user turn."""
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "user":
                last_user_idx = idx
                break

        context_messages = [
            {"role": m.get("role", ""), "content": str(m.get("content", ""))}
            for idx, m in enumerate(messages)
            if idx != last_user_idx
        ]
        if not context_messages:
            return "default"

        serialized = json.dumps(context_messages, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    context_hash TEXT NOT NULL DEFAULT 'default',
                    embedding BLOB NOT NULL,
                    response_content TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    tokens_saved INTEGER NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )
            cache_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(semantic_cache);").fetchall()
            }
            if "context_hash" not in cache_cols:
                conn.execute(
                    "ALTER TABLE semantic_cache ADD COLUMN context_hash TEXT NOT NULL DEFAULT 'default';"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS failure_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    local_model TEXT NOT NULL DEFAULT 'unknown',
                    language TEXT DEFAULT 'python',
                    error_reason TEXT DEFAULT 'ast_fail',
                    created_at REAL NOT NULL
                );
                """
            )
            # Safe schema migration for existing SQLite databases created before `local_model` existed
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(failure_patterns);").fetchall()
            }
            if "local_model" not in cols:
                conn.execute(
                    "ALTER TABLE failure_patterns ADD COLUMN local_model TEXT NOT NULL DEFAULT 'unknown';"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_failure_patterns_model ON failure_patterns(local_model, id);"
            )
            conn.commit()

    def _load_cache_into_memory(self):
        """Loads bounded cached response embeddings into a NumPy 2D array for <1ms cosine search."""
        if not os.path.exists(self.db_path):
            return

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT prompt, embedding, response_content, model_used, tokens_saved, context_hash
                FROM semantic_cache
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.max_cache_entries,),
            ).fetchall()

        if not rows:
            return

        vec_list = []
        for prompt, emb_bytes, response, model, tokens, ctx_hash in reversed(rows):
            self.prompts.append(prompt)
            self.context_hashes.append(ctx_hash or "default")
            self.responses.append(response)
            self.models.append(model)
            self.tokens_saved.append(tokens)
            vec_list.append(np.frombuffer(emb_bytes, dtype=np.float32))

        if vec_list:
            self.embeddings = np.vstack(vec_list)

    def _load_failures_into_memory(self):
        """Loads recent failure pattern embeddings scoped to the active `local_model_tag`."""
        if not os.path.exists(self.db_path):
            return

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT prompt, embedding
                FROM failure_patterns
                WHERE local_model = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.local_model_tag, self.max_failure_memory),
            ).fetchall()

        if not rows:
            return

        vec_list = []
        for prompt, emb_bytes in reversed(rows):
            self.failure_prompts.append(prompt)
            vec_list.append(np.frombuffer(emb_bytes, dtype=np.float32))

        if vec_list:
            self.failure_embeddings = np.vstack(vec_list)

    def get(
        self,
        prompt: str,
        query_vec: Optional[np.ndarray] = None,
        context_hash: str = "default",
    ) -> Optional[CachedResult]:
        """Checks if a semantically equivalent verified prompt exists in the cache for the same context."""
        if not self.enabled or self.embeddings is None or len(self.prompts) == 0:
            return None

        q_vec = query_vec if query_vec is not None else self.encode_prompt(prompt)

        with self._lock:
            mask = np.array([ch == context_hash for ch in self.context_hashes], dtype=bool)
            if not np.any(mask):
                return None

            similarities = np.dot(self.embeddings, q_vec)
            masked_sims = np.where(mask, similarities, -1.0)
            best_idx = int(np.argmax(masked_sims))
            best_score = float(masked_sims[best_idx])
            if best_score < self.threshold:
                return None

            matched_prompt = self.prompts[best_idx]
            result = CachedResult(
                response_content=self.responses[best_idx],
                model_used=self.models[best_idx],
                similarity=best_score,
                matched_prompt=matched_prompt,
                tokens_saved=self.tokens_saved[best_idx],
            )

        self._increment_hit(matched_prompt, context_hash)
        return result

    def set(
        self,
        prompt: str,
        response_content: str,
        model_used: str,
        tokens_saved: int = 0,
        query_vec: Optional[np.ndarray] = None,
        context_hash: str = "default",
    ):
        """Saves a verified prompt and completion pair into bounded memory and SQLite."""
        if not self.enabled or not response_content:
            return

        vec = query_vec if query_vec is not None else self.encode_prompt(prompt)
        vec_bytes = vec.tobytes()

        with self._lock:
            self.prompts.append(prompt)
            self.context_hashes.append(context_hash)
            self.responses.append(response_content)
            self.models.append(model_used)
            self.tokens_saved.append(tokens_saved)

            if self.embeddings is None:
                self.embeddings = np.array([vec], dtype=np.float32)
            else:
                self.embeddings = np.vstack([self.embeddings, vec])

            # Evict oldest in-memory entries beyond max_cache_entries
            if len(self.prompts) > self.max_cache_entries:
                overflow = len(self.prompts) - self.max_cache_entries
                self.prompts = self.prompts[overflow:]
                self.context_hashes = self.context_hashes[overflow:]
                self.responses = self.responses[overflow:]
                self.models = self.models[overflow:]
                self.tokens_saved = self.tokens_saved[overflow:]
                self.embeddings = self.embeddings[overflow:]

            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO semantic_cache
                        (prompt, context_hash, embedding, response_content, model_used, tokens_saved, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            prompt,
                            context_hash,
                            vec_bytes,
                            response_content,
                            model_used,
                            tokens_saved,
                            time.time(),
                        ),
                    )
                    conn.execute(
                        """
                        DELETE FROM semantic_cache
                        WHERE id NOT IN (
                            SELECT id FROM semantic_cache ORDER BY id DESC LIMIT ?
                        )
                        """,
                        (self.max_cache_entries,),
                    )
                    conn.commit()
            except Exception as exc:
                logger.warning("Failed to persist semantic cache entry to SQLite: %s", exc)

    def has_similar_failure(
        self,
        prompt: str,
        failure_threshold: float = 0.85,
        query_vec: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float]:
        """Layer 3 (Episodic Memory): Returns (True, similarity) if prompt resembles a past local failure."""
        if (
            not self.enabled
            or self.failure_embeddings is None
            or len(self.failure_prompts) == 0
        ):
            return False, 0.0

        q_vec = query_vec if query_vec is not None else self.encode_prompt(prompt)
        with self._lock:
            sims = np.dot(self.failure_embeddings, q_vec)
            best_sim = float(np.max(sims))
        return (best_sim >= failure_threshold), best_sim

    def record_failure(
        self,
        prompt: str,
        language: str = "python",
        error_reason: str = "ast_fail",
        query_vec: Optional[np.ndarray] = None,
    ):
        """Records a failed local SLM prompt into model-scoped Episodic Failure Memory."""
        if not self.enabled or not prompt.strip():
            return

        vec = query_vec if query_vec is not None else self.encode_prompt(prompt)
        vec_bytes = vec.tobytes()

        with self._lock:
            # Skip near-identical failure patterns already stored
            if self.failure_embeddings is not None and len(self.failure_prompts) > 0:
                if float(np.max(np.dot(self.failure_embeddings, vec))) >= 0.96:
                    return

            self.failure_prompts.append(prompt)
            if self.failure_embeddings is None:
                self.failure_embeddings = np.array([vec], dtype=np.float32)
            else:
                self.failure_embeddings = np.vstack([self.failure_embeddings, vec])

            # Keep in-memory array bounded
            if len(self.failure_prompts) > self.max_failure_memory:
                self.failure_prompts = self.failure_prompts[-self.max_failure_memory :]
                self.failure_embeddings = self.failure_embeddings[-self.max_failure_memory :]

            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO failure_patterns
                        (prompt, embedding, local_model, language, error_reason, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            prompt,
                            vec_bytes,
                            self.local_model_tag,
                            language,
                            error_reason,
                            time.time(),
                        ),
                    )
                    conn.execute(
                        """
                        DELETE FROM failure_patterns
                        WHERE local_model = ?
                          AND id NOT IN (
                              SELECT id FROM failure_patterns
                              WHERE local_model = ?
                              ORDER BY id DESC
                              LIMIT ?
                          )
                        """,
                        (
                            self.local_model_tag,
                            self.local_model_tag,
                            self.max_failure_memory,
                        ),
                    )
                    conn.commit()
            except Exception as exc:
                logger.warning("Failed to persist episodic failure pattern to SQLite: %s", exc)

    def _increment_hit(self, prompt: str, context_hash: str = "default"):
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE prompt = ? AND context_hash = ?",
                    (prompt, context_hash),
                )
                conn.commit()
        except Exception as exc:
            logger.debug("Failed to increment semantic cache hit_count: %s", exc)