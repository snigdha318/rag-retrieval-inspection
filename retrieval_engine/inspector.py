import json
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Any, Optional

from retrieval_engine.chunker import chunk_text
from retrieval_engine.embedder import SimpleEmbedder
from retrieval_engine.store import SimpleVectorStore


@dataclass
class InspectorConfig:
    chunk_size: int = 300
    overlap: int = 50
    top_k: int = 5
    preview_chars: int = 220


class RetrievalInspector:
    def __init__(self, config: InspectorConfig, embedder: Optional[SimpleEmbedder] = None):
        self.config = config
        self.embedder = embedder or SimpleEmbedder()
        self.store = SimpleVectorStore()
        self._indexed = False

    def build_index(self, documents: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        documents: [{source: str, text: str}, ...]
        """
        all_chunks: List[Dict[str, Any]] = []

        for doc in documents:
            chunks = chunk_text(
                doc["text"],
                chunk_size=self.config.chunk_size,
                overlap=self.config.overlap
            )
            for c in chunks:
                c["source"] = doc["source"]
            all_chunks.extend(chunks)

        vectors = self.embedder.embed_texts([c["text"] for c in all_chunks])

        for chunk, vec in zip(all_chunks, vectors):
            self.store.add(vec, chunk)

        self._indexed = True

        return {
            "documents_indexed": len(documents),
            "chunks_indexed": len(all_chunks),
            "chunk_size": self.config.chunk_size,
            "overlap": self.config.overlap
        }

    def inspect_query(self, query: str) -> Dict[str, Any]:
        if not self._indexed:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_vec = self.embedder.embed_query(query)
        results = self.store.search(query_vec, top_k=self.config.top_k)

        formatted = []
        for rank, (score, meta) in enumerate(results, start=1):
            text = meta["text"].replace("\n", " ").strip()
            preview = (text[: self.config.preview_chars] + "…") if len(text) > self.config.preview_chars else text

            formatted.append({
                "rank": rank,
                "score": round(score, 6),
                "source": meta.get("source"),
                "chunk_id": meta.get("chunk_id"),
                "start_char": meta.get("start_char"),
                "end_char": meta.get("end_char"),
                "preview": preview
            })

        return {
            "query": query,
            "top_k": self.config.top_k,
            "results": formatted
        }

    def inspect_queries(self, queries: List[str]) -> Dict[str, Any]:
        run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        outputs = [self.inspect_query(q) for q in queries]
        return {"run_id": run_id, "outputs": outputs}


def save_run(run: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2, ensure_ascii=False)
