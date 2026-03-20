import asyncio

import numpy as np


class LocalEmbedding:
    """
    Embedding provider using Hugging Face Transformers (runs on-device).
    Model is downloaded and cached locally on first use (~110 MB for the default).

    Install the optional dependency:
        pip install navd-ai[local]
    """

    def __init__(
        self,
        model: str = "BAAI/bge-base-en-v1.5",
        dimensions: int = 768,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline

                self._pipeline = pipeline(
                    "feature-extraction",
                    model=self.model,
                    framework="pt",
                    return_tensors=False,
                )
            except ImportError:
                raise ImportError(
                    "transformers package not installed. "
                    "Run: pip install navd-ai[local]"
                )
        return self._pipeline

    def _embed_sync(self, text: str) -> np.ndarray:
        pipe = self._get_pipeline()
        # output is [[token_embeddings]] — shape [1, seq_len, hidden_dim]
        # pipeline may return a list or generator; first element is [seq_len, dim]
        result: list = list(pipe(text, truncation=True, max_length=512))  # type: ignore[arg-type]
        token_embeddings = np.array(result[0], dtype=np.float32)  # (seq_len, dim)
        # Mean pool
        pooled = token_embeddings.mean(axis=0)
        # L2 normalize
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm
        return pooled

    async def embed(self, text: str) -> np.ndarray:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._embed_sync, text)

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [await self.embed(t) for t in texts]
