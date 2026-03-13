# Chatbot Hỗ Trợ Sinh Viên 🎓

A Vietnamese university student support chatbot built on **FastAPI + LangChain + Chroma**.

Retrieval-Augmented Generation (RAG) pipeline:

```
Student question
      │
      ▼
[Retriever]  →  query Chroma (cosine similarity)  →  top-k chunks + scores
      │
      ▼
[Generator]  →  scores < threshold?  →  fallback answer
              →  scores ≥ threshold?  →  LLM (prompt + context) → grounded answer
      │
      ▼
FastAPI  POST /api/v1/chat  →  { answer, retrieved_chunks, scores, fallback_used }
```

---

## Project structure

```
DATN/
├── app/
│   ├── main.py                  # FastAPI app & middleware
│   ├── api/
│   │   └── chat.py              # POST /api/v1/chat endpoint
│   ├── rag/
│   │   ├── indexer.py           # Document loading, splitting, Chroma build
│   │   ├── retriever.py         # Similarity search → (Doc, relevance_score)
│   │   └── generator.py        # LLM chain + fallback logic
│   ├── services/
│   │   └── chat_service.py     # Orchestrates retrieve → generate
│   ├── core/
│   │   └── config.py           # Pydantic Settings (reads .env)
│   └── schemas/
│       └── chat.py             # Pydantic request/response models
│
├── data/
│   ├── raw/                    # Source documents (.txt, .pdf)
│   │   ├── faq.txt
│   │   ├── academic_regulations.txt
│   │   ├── gpa_rules.txt
│   │   ├── tuition_policy.txt
│   │   └── administrative_guide.txt
│   ├── processed/              # (reserved for future preprocessing)
│   └── chroma_db/              # Persisted Chroma vector store
│
├── scripts/
│   ├── ingest_documents.py     # Inspect docs before indexing
│   ├── build_index.py          # Build / rebuild Chroma index
│   └── evaluate.py             # Offline Q&A evaluation
│
├── tests/
│   └── test_chat.py
│
├── requirements.txt
├── .env.example
└── pytest.ini
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux
```

Edit `.env` and set your LLM provider:

```ini
# Option A — OpenAI (cloud)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...

# Option B — Ollama (local, free)
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3
```

### 3. Build the Chroma index

```bash
python scripts/build_index.py
```

Add your own `.txt` or `.pdf` files to `data/raw/` before running.
To rebuild after adding new documents:

```bash
python scripts/build_index.py --force-rebuild
```

### 4. Start the API server

```bash
uvicorn app.main:app --reload
```

Interactive docs: http://localhost:8000/docs

### 5. Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Học phí phải đóng trước ngày mấy?"}'
```

**Response:**

```json
{
  "answer": "Học phí học kỳ 1 phải đóng trước ngày 15 tháng 8 (đợt 1) ...",
  "retrieved_chunks": [
    {
      "content": "Hạn đóng học phí đợt 1: trước ngày 15 tháng 8 ...",
      "source": "data/raw/tuition_policy.txt",
      "relevance_score": 0.7841
    }
  ],
  "scores": [0.7841, 0.6523, 0.5012, 0.4108],
  "fallback_used": false
}
```

---

## Running tests

```bash
pytest tests/ -v
```

## Running offline evaluation

```bash
python scripts/evaluate.py
```

Results are saved to `scripts/eval_results.json`.

---

## Configuration reference

All settings are read from `.env` (see `.env.example`).

| Variable             | Default                                        | Description                              |
|----------------------|------------------------------------------------|------------------------------------------|
| `LLM_PROVIDER`       | `openai`                                       | `openai` or `ollama`                     |
| `OPENAI_API_KEY`     | —                                              | Required when `LLM_PROVIDER=openai`      |
| `OPENAI_MODEL`       | `gpt-3.5-turbo`                                | OpenAI chat model name                   |
| `OLLAMA_MODEL`       | `llama3`                                       | Ollama model name                        |
| `EMBEDDING_MODEL`    | `paraphrase-multilingual-MiniLM-L12-v2`        | HuggingFace sentence-transformers model  |
| `TOP_K`              | `4`                                            | Number of chunks retrieved per query     |
| `MIN_RELEVANCE_SCORE`| `0.30`                                         | Fallback threshold (cosine similarity)   |

---

## Extending the project

The codebase is intentionally minimal to make future extension straightforward.

| Goal | Where to start |
|------|---------------|
| Add more knowledge sources | Drop files into `data/raw/` and run `build_index.py --force-rebuild` |
| Swap the embedding model | Change `EMBEDDING_MODEL` in `.env` and rebuild the index |
| Swap the LLM | Change `LLM_PROVIDER` / model settings in `.env` |
| Add tool-calling or a ReAct agent | Replace `app/services/chat_service.py` with an agent pipeline (TODO markers in `generator.py`) |
| Add conversation history | Wrap the chain in `RunnableWithMessageHistory` (LangChain) |
| Add a web front-end | Use the `/api/v1/chat` endpoint from any front-end framework |

---

## Tech stack

| Component | Library |
|-----------|---------|
| Web framework | FastAPI + Uvicorn |
| LLM abstraction | LangChain (LCEL chains) |
| Document loading & splitting | `langchain-community`, `langchain-text-splitters` |
| Embeddings | `sentence-transformers` via `langchain-community` |
| Vector store | Chroma (persistent, local) via `langchain-chroma` |
| Config management | Pydantic Settings |
| Testing | pytest |
