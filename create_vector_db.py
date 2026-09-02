import os

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Folder containing all PDFs
PDF_FOLDER = "documents"

# Folder where FAISS index will be stored
VECTOR_DB_PATH = "vectorstore"

# Load all PDF documents
all_documents = []

print("Loading PDF files...\n")

for file in os.listdir(PDF_FOLDER):
    if file.lower().endswith(".pdf"):
        pdf_path = os.path.join(PDF_FOLDER, file)
        print(f"Loading: {file}")

        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        all_documents.extend(docs)

print(f"\nTotal Pages Loaded: {len(all_documents)}")

# Split documents into chunks
print("\nSplitting documents into chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

documents = text_splitter.split_documents(all_documents)

print(f"Total Chunks Created: {len(documents)}")

# Load embedding model
print("\nLoading embedding model...")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS vector database
print("\nCreating FAISS Vector Database...")

vector_db = FAISS.from_documents(documents, embedding)

# Save database
vector_db.save_local(VECTOR_DB_PATH)

print("\n====================================")
print("Vector Database Created Successfully!")
print(f"Saved at: {VECTOR_DB_PATH}")
print("====================================")