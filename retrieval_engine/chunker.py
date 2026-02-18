from typing import List, Dict


def chunk_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> List[Dict]:
    """
    Very simple character-based chunking.
    Returns chunks with minimal metadata so we can inspect behavior.
    """
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]

        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_char": start,
            "end_char": min(end, len(text))
        })

        chunk_id += 1
        start = end - overlap

    return chunks