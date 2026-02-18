from pathlib import Path
from typing import List, Dict


def load_documents(doc_dir: str) -> List[Dict]:
    """
    Loads .txt files from a directory and returns [{source, text}, ...]
    """
    base = Path(doc_dir)
    if not base.exists():
        raise FileNotFoundError(f"Document directory not found: {doc_dir}")

    docs = []
    for path in sorted(base.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append({"source": path.name, "text": text})

    if not docs:
        raise ValueError(f"No .txt documents found in: {doc_dir}")

    return docs
