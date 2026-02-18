import numpy as np
from typing import List, Dict


class SimpleVectorStore:
    def __init__(self):
        self.vectors = []
        self.metadata = []

    def add(self, vector: np.ndarray, meta: Dict):
        self.vectors.append(vector)
        self.metadata.append(meta)

    def search(self, query_vector: np.ndarray, top_k: int = 5):
        scores = []

        for idx, vector in enumerate(self.vectors):
            score = float(np.dot(query_vector, vector))
            scores.append((score, self.metadata[idx]))

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:top_k]
