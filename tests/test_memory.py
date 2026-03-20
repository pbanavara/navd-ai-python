import json
import os
import shutil
import tempfile
import time

import numpy as np
import pytest

from navd import Memory


class MockEmbedding:
    """Deterministic embedding provider for tests."""

    dimensions = 4

    async def embed(self, text: str) -> np.ndarray:
        rng = np.random.RandomState(abs(hash(text[:50])) % (2**31))
        vec = rng.randn(self.dimensions).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [await self.embed(t) for t in texts]


@pytest.fixture
def tmp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


async def test_basic_append_creates_log(tmp_dir):
    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=10_000) as mem:
        await mem.append("user", "hello world")

    log_path = os.path.join(tmp_dir, "conversations.log")
    assert os.path.exists(log_path)

    lines = log_path and open(log_path).readlines()
    assert len(lines) == 1
    turn = json.loads(lines[0])
    assert turn["role"] == "user"
    assert turn["text"] == "hello world"
    assert "ts" in turn


async def test_chunking_creates_index(tmp_dir):
    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=100) as mem:
        for i in range(10):
            await mem.append("user", f"message {i}: " + "x" * 20)

    assert os.path.exists(os.path.join(tmp_dir, "embeddings.arrow"))


async def test_query_returns_sorted_results(tmp_dir):
    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=50) as mem:
        await mem.append("user", "python programming language")
        await mem.append("assistant", "python is great for data science")
        await mem.append("user", "tell me about javascript")
        await mem.append("assistant", "javascript runs in browsers")

    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=50) as mem2:
        results = await mem2.query("python", top_k=3)

    assert isinstance(results, list)
    for r in results:
        assert hasattr(r, "text")
        assert hasattr(r, "score")
    # Scores must be in descending order
    for a, b in zip(results, results[1:]):
        assert a.score >= b.score


async def test_query_empty_memory(tmp_dir):
    async with Memory(dir=tmp_dir, embedding=MockEmbedding()) as mem:
        results = await mem.query("anything")
    assert results == []


async def test_idempotent_close(tmp_dir):
    mem = Memory(dir=tmp_dir, embedding=MockEmbedding())
    await mem.close()  # no content, should not raise


async def test_crash_recovery(tmp_dir):
    """Un-indexed log tail is detected and backfilled on next open."""
    log_path = os.path.join(tmp_dir, "conversations.log")
    with open(log_path, "w") as f:
        for i in range(5):
            turn = {"ts": int(time.time() * 1000), "role": "user", "text": f"turn {i}"}
            f.write(json.dumps(turn) + "\n")

    # No index file exists — memory should detect orphaned bytes
    mem = Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=100)
    assert mem._log.position > 0
    assert mem._bytes_since_last_embed > 0
    await mem.close()

    assert os.path.exists(os.path.join(tmp_dir, "embeddings.arrow"))


async def test_query_result_text_is_valid_jsonl(tmp_dir):
    """Each returned chunk should be parseable JSONL."""
    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=80) as mem:
        for i in range(6):
            await mem.append("user", f"turn number {i} with some padding text here")

    async with Memory(dir=tmp_dir, embedding=MockEmbedding(), chunk_size=80) as mem2:
        results = await mem2.query("turn number", top_k=5)

    for r in results:
        for line in r.text.strip().splitlines():
            if line.strip():
                parsed = json.loads(line)
                assert "role" in parsed
                assert "text" in parsed
