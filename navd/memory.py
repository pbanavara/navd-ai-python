import json
import os
import time
from dataclasses import dataclass
from typing import Any

from .embedding_index import EmbeddingIndex
from .log import AppendLog
from .similarity import top_k_similarity


@dataclass
class QueryResult:
    text: str
    score: float
    offset: int
    length: int


class Memory:
    """
    Persistent conversational memory backed by two files:
      - conversations.log  — append-only JSONL of every turn
      - embeddings.arrow   — Arrow IPC stream of (vector, norm, offset, length)

    Raw conversations are the source of truth; embeddings are a spatial index
    over byte ranges, not copies of the content.
    """

    DEFAULT_CHUNK_SIZE = 10 * 1024  # 10 KB

    def __init__(
        self,
        dir: str,
        embedding: Any,  # EmbeddingProvider
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.dir = dir
        self.embedding = embedding
        self.chunk_size = chunk_size

        os.makedirs(dir, exist_ok=True)

        self._log = AppendLog(os.path.join(dir, "conversations.log"))
        self._index = EmbeddingIndex(
            os.path.join(dir, "embeddings.arrow"), embedding.dimensions
        )

        # Crash recovery: detect log bytes not yet reflected in the index
        last_indexed_end = self._index.last_indexed_end()
        log_end = self._log.position

        if last_indexed_end < log_end:
            self._chunk_start_offset = last_indexed_end
            self._bytes_since_last_embed = log_end - last_indexed_end
        else:
            self._chunk_start_offset = log_end
            self._bytes_since_last_embed = 0

    async def append(self, role: str, text: str) -> None:
        """Append a conversation turn. Embeds and indexes when the chunk threshold is reached."""
        turn = {"ts": int(time.time() * 1000), "role": role, "text": text}
        line = json.dumps(turn, ensure_ascii=False)

        _, length = self._log.append(line)
        self._bytes_since_last_embed += length

        if self._bytes_since_last_embed >= self.chunk_size:
            await self._flush_chunk()

    async def _flush_chunk(self) -> None:
        offset = self._chunk_start_offset
        length = self._bytes_since_last_embed

        chunk_text = self._log.read(offset, length)
        vector = await self.embedding.embed(chunk_text)

        self._index.append([{"vector": vector, "offset": offset, "length": length}])
        self._index.flush()

        self._chunk_start_offset = self._log.position
        self._bytes_since_last_embed = 0

    async def query(self, text: str, top_k: int = 5) -> list[QueryResult]:
        """Semantic search over indexed chunks. Returns up to top_k results."""
        query_vec = await self.embedding.embed(text)
        vectors, norms, offsets, lengths = self._index.read_all()

        hits = top_k_similarity(query_vec, vectors, norms, top_k)

        results = []
        for hit in hits:
            offset = int(offsets[hit.index])
            length = int(lengths[hit.index])
            chunk_text = self._log.read(offset, length)
            results.append(
                QueryResult(
                    text=chunk_text,
                    score=hit.score,
                    offset=offset,
                    length=length,
                )
            )

        return results

    async def close(self) -> None:
        """Flush the current (possibly partial) chunk, then close all resources."""
        if self._bytes_since_last_embed > 0:
            await self._flush_chunk()
        self._index.close()
        self._log.close()

    async def __aenter__(self) -> "Memory":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
