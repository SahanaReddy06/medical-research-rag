import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.documents import Document

CHUNKS_DIR = "data/chunks"
FAISS_DIR = "embeddings/faiss_index"

os.makedirs("embeddings", exist_ok=True)

def create_faiss_index():
    documents = []

    for file in os.listdir(CHUNKS_DIR):
        if file.endswith(".txt"):
            file_path = os.path.join(CHUNKS_DIR, file)

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            # Split on chunk markers
            chunks = text.split("--- CHUNK ")

            for chunk in chunks:
                chunk = chunk.strip()
                if len(chunk) > 100:
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={"source": file}
                        )
                    )

    print(f"Total chunks loaded: {len(documents)}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(documents, embeddings)

    vectorstore.save_local(FAISS_DIR)

    print("FAISS index saved successfully")

if __name__ == "__main__":
    create_faiss_index()
