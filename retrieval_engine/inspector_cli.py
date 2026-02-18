import json
from pathlib import Path

from retrieval_engine.load_texts import load_documents
from retrieval_engine.inspector import RetrievalInspector, InspectorConfig, save_run


def load_queries(path: str):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["queries"]


def print_run(run: dict):
    print(f"\nRun ID: {run['run_id']}\n")

    for block in run["outputs"]:
        print("=" * 80)
        print(f"Query: {block['query']}")
        print("=" * 80)

        for r in block["results"]:
            print(f"Rank {r['rank']} | Score: {r['score']}")
            print(f"Source: {r['source']} | chunk_id: {r['chunk_id']} | chars: {r['start_char']}-{r['end_char']}")
            print(f"Preview: {r['preview']}")
            print("-" * 80)


if __name__ == "__main__":
    # Paths
    doc_dir = "data/documents"
    queries_path = "retrieval_engine/queries.json"
    out_path = "outputs/retrieval_run.json"

    Path("outputs").mkdir(exist_ok=True)

    # Config (tweak here deliberately, one variable at a time)
    config = InspectorConfig(chunk_size=300, overlap=50, top_k=5, preview_chars=220)

    documents = load_documents(doc_dir)
    queries = load_queries(queries_path)

    inspector = RetrievalInspector(config)
    index_meta = inspector.build_index(documents)
    print(f"Indexed: {index_meta}")

    run = inspector.inspect_queries(queries)
    save_run(run, out_path)

    print_run(run)
    print(f"\nSaved run to: {out_path}\n")
