"""Typed settings, resolved once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
GOLDEN_DIR = REPO_ROOT / "golden"
REPORT_DIR = REPO_ROOT / "eval_reports"

#: Every age calculation is taken against this date rather than today, so the
#: golden dataset does not silently drift as real time passes. Bumping it is a
#: deliberate act that shows up as an eval regression if the corpus disagrees.
EVAL_ASOF = date(2026, 12, 1)


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    base_delay_s: float = 0.05
    max_delay_s: float = 1.0
    jitter: float = 0.25
    timeout_s: float = 5.0


@dataclass(frozen=True)
class Settings:
    llm_backend: str = "stub"
    llm_model: str = "deterministic-v1"
    llm_base_url: str | None = None
    llm_api_key: str | None = None

    #: Defaults below are the winners of the sweeps in experiments/, not
    #: guesses. bge-small beat all-mpnet-base-v2 on this corpus at half the
    #: dimensions and a third of the build time (experiments/results/
    #: embeddings.md), and markdown_section at 400/60 beat every other
    #: chunking configuration (experiments/results/chunking.md). Change one
    #: and the index fingerprint changes with it, so nothing stale is served.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    vector_store: str = "chroma"
    chroma_path: Path = REPO_ROOT / ".chroma"
    collection: str = "policies"
    chunk_strategy: str = "markdown_section"
    chunk_size: int = 400
    chunk_overlap: int = 60
    top_k: int = 4

    mcp_auth_token: str = "local-dev-token"
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    #: Below this the decide phase escalates instead of answering.
    min_decision_confidence: float = 0.55

    @classmethod
    def from_env(cls) -> Settings:
        retry = RetryPolicy(
            attempts=int(os.environ.get("DESKGRAPH_RETRY_ATTEMPTS", "3")),
            timeout_s=float(os.environ.get("DESKGRAPH_TOOL_TIMEOUT", "5.0")),
        )
        return cls(
            llm_backend=os.environ.get("DESKGRAPH_LLM_BACKEND", "stub"),
            llm_model=os.environ.get("DESKGRAPH_LLM_MODEL", "deterministic-v1"),
            llm_base_url=os.environ.get("DESKGRAPH_LLM_BASE_URL"),
            llm_api_key=os.environ.get("DESKGRAPH_LLM_API_KEY"),
            embedding_model=os.environ.get(
                "DESKGRAPH_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ),
            vector_store=os.environ.get("DESKGRAPH_VECTOR_STORE", "chroma"),
            chunk_strategy=os.environ.get("DESKGRAPH_CHUNK_STRATEGY", "markdown_section"),
            mcp_auth_token=os.environ.get("DESKGRAPH_MCP_TOKEN", "local-dev-token"),
            retry=retry,
        )
