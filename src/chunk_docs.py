import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT_DIR = "data/processed"
OUTPUT_DIR = "data/chunks"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def chunk_documents():
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".txt")]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    for file in files:
        file_path = os.path.join(INPUT_DIR, file)

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = splitter.split_text(text)

        output_file = file.replace(".txt", "_chunks.txt")
        output_path = os.path.join(OUTPUT_DIR, output_file)

        with open(output_path, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(chunks):
                f.write(f"\n--- CHUNK {i+1} ---\n")
                f.write(chunk)

        print(f"Created {len(chunks)} chunks from {file}")

if __name__ == "__main__":
    chunk_documents()
