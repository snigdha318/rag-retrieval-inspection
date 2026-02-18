from sentence_transformers import SentenceTransformer
from typing import List


class SimpleEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]):
        return self.model.encode(texts, normalize_embeddings=True)

    def embed_query(self, query: str):
        return self.model.encode([query], normalize_embeddings=True)[0]
