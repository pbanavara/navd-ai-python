# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`navd-ai` is a Python library providing persistent conversational memory for AI agents — an append-only JSONL log paired with an Apache Arrow embedding index, with no database required.

## Commands

```bash
# Install for development
pip install -e ".[dev]"

# Install with embedding providers
pip install -e ".[openai]"    # OpenAI embeddings
pip install -e ".[local]"     # Local HuggingFace embeddings
pip install -e ".[all]"       # All optional dependencies

# Run tests
pytest
pytest tests/test_memory.py::test_name  # Single test

# Build
python -m build
```

## Architecture

The library uses a **dual-storage design**:

1. **AppendLog** (`log.py`) — source of truth. Append-only JSONL file storing `{ts, role, text}` per conversation turn. Tracks byte offsets for O(1) random access.

2. **EmbeddingIndex** (`embedding_index.py`) — Apache Arrow IPC stream file storing `{vector, norm, offset, length}` per chunk. Does *not* duplicate text — only stores metadata pointing back into the log. Uses a smart append strategy: strips the schema prefix and replaces the EOS marker to avoid full rewrites.

3. **Memory** (`memory.py`) — the public API. Accumulates text until `chunk_size` (default 10KB) is reached, then embeds the chunk and appends to both stores. On restart, detects any unindexed tail in the log and backfills the index automatically.

**Data flow for `append(role, text)`:**
- Write turn to JSONL log immediately
- Accumulate text; when `chunk_size` exceeded → call embedding provider → write vector + offsets to Arrow index

**Data flow for `query(text, top_k)`:**
- Embed query text
- Load all vectors from Arrow index
- Brute-force cosine similarity O(n×d) against precomputed norms
- Return top-k `QueryResult(text, score, offset, length)`, reading text from log via byte offsets

**Embedding providers** implement the `EmbeddingProvider` protocol (`types.py`) with async `embed(text) → list[float]` and `embed_batch(texts) → list[list[float]]`. Concrete implementations: `OpenAIEmbedding` (1536-dim, text-embedding-3-small) and `LocalEmbedding` (768-dim, BAAI/bge-base-en-v1.5 via HuggingFace with mean pooling + L2 norm).

## Public API

```python
from navd import Memory, QueryResult, EmbeddingProvider

async with Memory(dir="path/", embedding=provider) as mem:
    await mem.append("user", "Hello")
    results: list[QueryResult] = await mem.query("Hello", top_k=5)
```

## Test Configuration

Tests use `pytest-asyncio` with `asyncio_mode = "auto"` (set in `pyproject.toml`). All test coroutines run without explicit `@pytest.mark.asyncio` decoration.
