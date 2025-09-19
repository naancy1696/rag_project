# RAG-powered Conversational QA (Ready Tensor)

## What
A small Retrieval-Augmented Generation (RAG) demo:
- FAISS vector store (local)
- SentenceTransformers embeddings (all-MiniLM-L6-v2)
- Flan-T5 (google/flan-t5-base) as the local generator
- LangChain orchestration

## Run locally (quick)
1. Create venv & activate
   ```bash
   python -m venv venv
   source venv/bin/activate    # Windows PowerShell: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
