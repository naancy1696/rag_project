# my_loader.py

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter


# ✅ 1. Load your TXT file
# Use raw string (r"...") or forward slashes to avoid escape errors
loader = TextLoader(r"C:\Users\H P\OneDrive\Desktop\Naancy.G\rag_project\data\DATA-Readytensor.txt")
docs = loader.load()
print(f"✅ Loaded {len(docs)} document(s)")

# ✅ 2. Split text into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,   # <= 512 tokens (safe for Flan-T5)
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)
print(f"✅ Split into {len(chunks)} chunks")

# ✅ 3. Create embeddings with HuggingFace
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ✅ 4. Store embeddings into FAISS vector database
vectorstore = FAISS.from_documents(chunks, embeddings)
print("✅ Vectorstore created successfully")

# ✅ 5. Test a sample query
query = "What is this document about?"
results = vectorstore.similarity_search(query, k=1)

print("\n🔎 Result 1:\n")
print(results[0].page_content[:500])  # Print first 500 chars of best result

 #6.Sving the FAISS index for reuse
vectorstore.save_local("faiss_index")
print("✅ FAISS index saved")






