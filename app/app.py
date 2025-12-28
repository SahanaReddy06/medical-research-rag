import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

PDF_DIR = "data/pdfs"
FAISS_DIR = "embeddings/faiss_index"

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs("embeddings", exist_ok=True)

@st.cache_resource
def load_llm():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=300
    )

def process_pdfs_and_create_index():
    documents = []

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    for pdf in pdf_files:
        loader = PyPDFLoader(os.path.join(PDF_DIR, pdf))
        pages = loader.load()

        for page in pages:
            chunks = splitter.split_text(page.page_content)
            for chunk in chunks:
                documents.append(chunk)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(documents, embeddings)
    vectorstore.save_local(FAISS_DIR)

    return vectorstore

def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

def get_answer(question, k=3):
    vectorstore = load_vectorstore()
    llm = load_llm()

    docs = vectorstore.similarity_search(question, k=k)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a medical research assistant.
Answer the question ONLY using the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm(prompt)
    return response[0]["generated_text"]

# ---------------- UI ----------------

st.set_page_config(page_title="Medical Research Assistant", layout="wide")

st.title("🩺 Medical Research Assistant (RAG)")

st.subheader("📄 Upload Medical Research PDFs")
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    for file in uploaded_files:
        with open(os.path.join(PDF_DIR, file.name), "wb") as f:
            f.write(file.read())

    if st.button("Process PDFs"):
        with st.spinner("Processing PDFs and building knowledge base..."):
            process_pdfs_and_create_index()
        st.success("PDFs processed successfully! You can now ask questions.")

st.divider()

st.subheader("❓ Ask a Medical Question")
question = st.text_input("Enter your question")

if st.button("Ask"):
    if question.strip() == "":
        st.warning("Please enter a question")
    else:
        with st.spinner("Searching papers and generating answer..."):
            answer = get_answer(question)

        st.subheader("Answer")
        st.write(answer)
