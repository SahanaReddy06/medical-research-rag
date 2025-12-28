from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

FAISS_DIR = "embeddings/faiss_index"

def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore

def retrieve_chunks(query, k=3):
    vectorstore = load_retriever()
    docs = vectorstore.similarity_search(query, k=k)
    return docs

if __name__ == "__main__":
    query = "What are the key findings related to antibiotic resistance?"
    results = retrieve_chunks(query)

    print("\nRetrieved Chunks:\n")
    for i, doc in enumerate(results):
        print(f"--- Chunk {i+1} ---")
        print(doc.page_content[:500])
        print("\n")
