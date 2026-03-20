from dataclasses import dataclass

import numpy as np


@dataclass
class SimilarityHit:
    index: int
    score: float


def top_k_similarity(
    query: np.ndarray,
    vectors: np.ndarray,
    norms: np.ndarray,
    top_k: int,
) -> list[SimilarityHit]:
    """Brute-force cosine similarity. O(n*d), fast enough for personal scale."""
    if len(vectors) == 0:
        return []

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0:
        return []

    dots = vectors @ query  # (n,)
    denom = norms * query_norm
    denom = np.where(denom == 0, 1e-10, denom)
    scores = dots / denom

    k = min(top_k, len(scores))
    if k == len(scores):
        indices = np.argsort(-scores)
    else:
        part = np.argpartition(-scores, k)[:k]
        indices = part[np.argsort(-scores[part])]

    return [SimilarityHit(index=int(i), score=float(scores[i])) for i in indices]
