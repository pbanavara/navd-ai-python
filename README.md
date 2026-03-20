# navd-ai

Persistent conversational memory for AI agents — append-only log + embedding index, zero databases.

## How it works

navd-ai uses a dual-storage design:

- **Append-only JSONL log** — source of truth. Every conversation turn is written immediately with a timestamp, role, and text. Byte offsets are tracked for fast retrieval.
- **Apache Arrow IPC index** — stores embedding vectors + metadata (offset, length) pointing back into the log. Text is never duplicated. New batches are appended in-place without rewriting the file.

On restart, any unindexed tail in the log is automatically backfilled into the index.

## Installation

```bash
# Core only (bring your own embedding provider)
pip install navd-ai

# With OpenAI embeddings
pip install "navd-ai[openai]"

# With local HuggingFace embeddings (BAAI/bge-base-en-v1.5)
pip install "navd-ai[local]"

# Everything
pip install "navd-ai[all]"
```

## Usage

```python
import asyncio
from navd import Memory
from navd.embeddings.openai import OpenAIEmbedding  # or LocalEmbedding

async def main():
    provider = OpenAIEmbedding()  # requires OPENAI_API_KEY

    async with Memory(dir="./memory", embedding=provider) as mem:
        await mem.append("user", "What is the capital of France?")
        await mem.append("assistant", "The capital of France is Paris.")

        results = await mem.query("France capital", top_k=3)
        for r in results:
            print(f"[{r.score:.3f}] {r.text}")

asyncio.run(main())
```

### Custom embedding provider

Implement the `EmbeddingProvider` protocol:

```python
from navd import EmbeddingProvider

class MyProvider:
    @property
    def dimensions(self) -> int:
        return 512

    async def embed(self, text: str) -> list[float]:
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...
```

## API

### `Memory(dir, embedding, chunk_size=10_000)`

| Parameter | Description |
|-----------|-------------|
| `dir` | Directory to store log and index files |
| `embedding` | An `EmbeddingProvider` instance |
| `chunk_size` | Bytes of text to accumulate before embedding (default: 10KB) |

Use as an async context manager or call `await mem.close()` explicitly.

### `Memory.append(role, text)`

Appends a conversation turn. Role is an arbitrary string (e.g. `"user"`, `"assistant"`).

### `Memory.query(text, top_k=5) -> list[QueryResult]`

Returns the top-k most semantically similar chunks. Each `QueryResult` has:
- `text` — the retrieved text
- `score` — cosine similarity score
- `offset`, `length` — byte position in the log

## Embedding providers

| Provider | Model | Dimensions | Extra dependency |
|----------|-------|-----------|-----------------|
| `OpenAIEmbedding` | text-embedding-3-small | 1536 | `openai` |
| `LocalEmbedding` | BAAI/bge-base-en-v1.5 | 768 | `transformers`, `torch` |

## Requirements

- Python ≥ 3.10
- pyarrow ≥ 14.0
- numpy ≥ 1.24

## License

MIT
