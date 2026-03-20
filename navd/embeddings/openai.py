import numpy as np


class OpenAIEmbedding:
    """
    Embedding provider using the OpenAI API.

    Install the optional dependency:
        pip install navd-ai[openai]
    """

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import AsyncOpenAI

                self._client = AsyncOpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError(
                    "openai package not installed. Run: pip install navd-ai[openai]"
                )
        return self._client

    async def embed(self, text: str) -> np.ndarray:
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        client = self._get_client()
        response = await client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
        )
        return [np.array(item.embedding, dtype=np.float32) for item in response.data]
