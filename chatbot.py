from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# -----------------------------
# Load Embedding Model
# -----------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Load FAISS Vector Database
# -----------------------------
db = FAISS.load_local(
    "vectorstore",
    embedding,
    allow_dangerous_deserialization=True
)

# -----------------------------
# Load FLAN-T5 Model
# -----------------------------
MODEL_NAME = "google/flan-t5-base"

print("Loading FLAN-T5 model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("Model Loaded Successfully!")

# -----------------------------
# Chat Function
# -----------------------------
def ask_bot(question):

    # Retrieve top 5 relevant chunks
    docs = db.similarity_search(question, k=5)

    # Build context
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not found, say:
"I couldn't find the answer in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Collect source PDFs
    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1
        sources.append(f"{source} (Page {page})")

    # Remove duplicates
    sources = list(dict.fromkeys(sources))

    return answer, sources
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.3
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer

# -----------------------------
# Terminal Chat Loop
# -----------------------------
print("\n==============================")
print("Perplexity AI Clone")
print("Type 'exit' to quit")
print("==============================")

if __name__ == "__main__":

    print("\n==============================")
    print("Perplexity AI Clone")
    print("Type 'exit' to quit")
    print("==============================")

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        answer = ask_bot(question)

        print("\nAI:", answer)