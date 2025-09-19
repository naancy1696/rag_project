# qa_chat.py
import os
from langchain.chains import ConversationalRetrievalChain
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

# -----------------------------
# 1️⃣ Check if FAISS index exists
# -----------------------------
INDEX_DIR = "faiss_index"
if not os.path.exists(INDEX_DIR):
    print(f"❌ FAISS index not found at '{INDEX_DIR}/'. Please run ingest.py first.")
    exit()

# -----------------------------
# 2️⃣ Load embeddings and FAISS index
# -----------------------------
print("🔹 Loading embeddings and FAISS index...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

# -----------------------------
# 3️⃣ Build retriever
# -----------------------------
retriever = db.as_retriever(search_kwargs={"k": 3})

# -----------------------------
# 4️⃣ Load local HuggingFace model (Flan-T5)
# -----------------------------
print("🔹 Loading Flan-T5 LLM...")
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=-1,   # CPU = -1, GPU = 0
    max_length=512
)
llm = HuggingFacePipeline(pipeline=generator)

# -----------------------------
# 5️⃣ Create Conversational Retrieval Chain
# -----------------------------
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# -----------------------------
# 6️⃣ Chat loop
# -----------------------------
chat_history = []
print("🤖 RAG Assistant ready! Type 'exit' to quit.")

while True:
    query = input("\n📝 You: ")
    if query.strip().lower() in ["exit", "quit"]:
        print("👋 Exiting chat.")
        break

    # Run QA chain
    result = qa.invoke({"question": query, "chat_history": chat_history})
    answer_text = result.get("answer", "").strip()
    sources = result.get("source_documents", [])

    # Deduplicate sources
    seen = set()
    sources_list = []
    for doc in sources:
        src = doc.metadata.get("source", "")
        if src and src not in seen:
            seen.add(src)
            sources_list.append(src)

    # Print answer & sources
    print("\n🤖 Assistant:", answer_text if answer_text else "Sorry, couldn't find enough information.")
    print("📚 Sources:", sources_list)

    # Update chat history
    chat_history.append((query, answer_text))
