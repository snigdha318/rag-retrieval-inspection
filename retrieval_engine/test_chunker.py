from chunker import chunk_text

if __name__ == "__main__":
    text = "This is a sample document. " * 40
    chunks = chunk_text(text)

    print(f"Total chunks: {len(chunks)}\n")

    for chunk in chunks[:2]:
        print(chunk)
        print("------")
