import os
from langchain_community.document_loaders import PyPDFLoader

PDF_DIR = "data/pdfs"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_pdfs():
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

    print(f"Found {len(pdf_files)} PDF files")

    for pdf in pdf_files:
        pdf_path = os.path.join(PDF_DIR, pdf)
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        full_text = ""
        for page in pages:
            full_text += page.page_content + "\n"

        output_file = pdf.replace(".pdf", ".txt")
        output_path = os.path.join(OUTPUT_DIR, output_file)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full_text)

        print(f"Processed: {pdf}")

if __name__ == "__main__":
    load_pdfs()
