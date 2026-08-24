# Chat with Your Notes — Local RAG Application

> **Zero cost. Zero cloud APIs for embeddings. Full privacy. Production-grade security.**

A full-stack Retrieval-Augmented Generation (RAG) application that lets you upload PDF documents and chat with them using locally-running embeddings and free-tier LLM APIs (Groq / Gemini).

---

## ⚡ Quick Start: How to Run the Project

### Prerequisites
- Python 3.11+
- Groq API key (free): https://console.groq.com
- (Optional) Gemini API key (free): https://aistudio.google.com

### Step 1: Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd rag-chat-pdfs
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables
Copy `.env.example` to `.env` and configure your API keys:
```bash
cp .env.example .env
```
Ensure `.env` contains:
```ini
GROQ_API_KEY=gsk_your_key_here
GEMINI_API_KEY=your_gemini_key_here  # optional
LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-20b
UPLOAD_SECRET=supersecretkey123
```

### Step 3: Start the Backend Server (Terminal 1)
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
*The FastAPI backend will start listening at `http://localhost:8000`.*

### Step 4: Start the Frontend UI (Terminal 2)
Open a new terminal window, navigate to the project directory, and run:
```bash
streamlit run frontend/app.py
```
*The Streamlit web interface will automatically open in your browser at `http://localhost:8501`.*

---

## 🖥️ How to Use the App (User Walkthrough)

1. **Access the App**: Open **`http://localhost:8501`** in your browser.
2. **Enter Upload Secret**: In the left sidebar, find the **X-Upload-Secret** field and type your secret (e.g. `supersecretkey123`).
3. **Upload Your PDF**: Click **Browse files** in the sidebar, select any PDF notes or document (up to 20MB), and click **Ingest Document**.
4. **Chat**: Once ingested, type any question in the chat box at the bottom.
5. **Inspect Citations**: Click the **📎 Sources retrieved** expander under any answer to see the exact document passages, page numbers, and similarity scores used to generate the response.
6. **Out-of-Scope Protection**: Ask a question not covered by your notes — the system will respond with *"I don't know based on the provided documents."* instead of hallucinating.

---

## 🏛️ Architecture

```mermaid
graph TD
    User([User Browser]) -->|HTTPS| ST[Streamlit Frontend<br/>frontend/app.py]
    ST -->|REST API only<br/>No API keys in frontend| FA[FastAPI Backend<br/>backend/main.py]

    subgraph Security Layer
        FA --> SL[security.py<br/>Magic bytes ∙ Size limit<br/>Path traversal ∙ Rate limit<br/>Session isolation ∙ Secret]
    end

    SL --> ING[ingestion.py<br/>pdfplumber page extraction]
    ING --> CHK[chunking.py<br/>tiktoken ~500 tokens + overlap]
    CHK --> DDP[SHA-256 deduplication]
    DDP --> EMB[embeddings.py<br/>all-MiniLM-L6-v2<br/>local · no API key]
    EMB --> VDB[(ChromaDB<br/>data/chroma_db<br/>persistent · per-session)]

    FA --> RAG[rag_chain.py<br/>retrieve → rewrite → prompt → generate]
    RAG --> VDB
    VDB --> RNK[rerank.py<br/>cross-encoder ms-marco<br/>top-10 → top-3]
    RNK --> LLM[llm_provider.py<br/>Groq · Gemini<br/>free tier only]
    LLM --> RESP[Response + Citations<br/>or I-dont-know fallback]

    style ST fill:#667eea,color:#fff
    style FA fill:#764ba2,color:#fff
    style VDB fill:#2d3748,color:#fff
    style LLM fill:#ec4899,color:#fff
```

---

## 🛠️ Tech Stack & Tradeoffs

| Layer | Choice | Reason |
|-------|--------|--------|
| **Embeddings** | `all-MiniLM-L6-v2` (local) | 80MB, 384-dim, CPU-friendly, no API cost, no data leaves your machine |
| **Vector store** | ChromaDB (local persistent) | SQLite-backed, zero infra, per-session isolation, cosine similarity |
| **Chunking** | Manual tiktoken (cl100k_base) | Full control over boundaries; sentence-aware splitting avoids mid-sentence cuts |
| **LLM** | Groq free tier (`openai/gpt-oss-20b`) + Gemini fallback | Groq gives ~500k free tokens/day; Gemini 1.5 Flash for backup |
| **Re-ranking** | `ms-marco-MiniLM-L-6-v2` cross-encoder | Significantly improves precision (retrieve 10, keep 3) at ~65MB local |
| **Backend** | FastAPI + uvicorn | Async, auto-docs (OpenAPI), Pydantic validation, CORS |
| **Frontend** | Streamlit | Rapid UI with zero JS; secrets never exposed to browser |
| **No LangChain** | Manual pipeline | Full transparency; understand every layer; no hidden magic |

---

## 🔒 Security Measures

| Threat | Mitigation |
|--------|-----------|
| **Malicious PDF upload** | Magic byte check (`%PDF`), 20MB size limit enforced before any parsing, `try/except` around pdfplumber |
| **Prompt injection** | Retrieved context wrapped in `<context>...</context>` delimiters; system prompt explicitly instructs model to treat contents as data only |
| **Path traversal** | Client filename never touches filesystem; UUID4 internal filenames; `sanitize_filename()` strips all path components |
| **Session hijacking** | UUIDs generated server-side; client cannot supply session IDs; ownership validated on every request |
| **Quota abuse / DoS** | `slowapi` rate limiting (20 req/hour per IP); file size cap |
| **API key exposure** | Keys loaded only from `.env` server-side; frontend has zero access to any key |
| **CORS** | Wildcard `*` only in dev (clearly commented); restrict `ALLOWED_ORIGINS` in production |
| **Write abuse** | `X-Upload-Secret` header required on `/upload`; constant-time comparison |
| **Stack trace leakage** | All exceptions caught at API boundary; generic messages to client; full details logged server-side only |
| **Input injection (Chroma)** | Metadata keys validated against `[a-zA-Z0-9_]+` regex before use in where-clauses |

---

## 📂 Project Structure

```
rag-chat-pdfs/
├── backend/
│   ├── main.py          # FastAPI: /sessions, /upload, /query, /health
│   ├── ingestion.py     # PDF text extraction (pdfplumber)
│   ├── chunking.py      # Token-aware chunking (tiktoken, overlap, SHA-256)
│   ├── embeddings.py    # Local SentenceTransformers wrapper (singleton)
│   ├── vectorstore.py   # ChromaDB: per-session collections, deduplication
│   ├── rag_chain.py     # Retrieve → rewrite → secure-prompt → generate → cite
│   ├── llm_provider.py  # Groq + Gemini free-tier abstraction
│   ├── rerank.py        # Cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2)
│   └── security.py      # Validation, sanitization, rate limiting helpers
├── frontend/
│   └── app.py           # Streamlit UI: upload, chat, source expanders
├── tests/
│   ├── test_chunking.py    # 12 unit tests
│   ├── test_retrieval.py   # 12 unit tests (embeddings + ChromaDB)
│   ├── test_security.py    # 29 unit tests + 6 integration tests
│   ├── test_phase4.py      # RAG Q&A test
│   ├── test_phase7.py      # FastAPI smoke test
│   └── test_evaluation.py  # 18-question benchmark evaluation
├── data/                # ChromaDB persistence (gitignored)
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
└── render.yaml
```

---

## 🧪 Running Tests & Benchmark Evaluation

```bash
# Run unit & security test suite (53 tests)
python -m pytest tests/ -v -m "not integration"

# Run 18-question evaluation benchmark
python tests/test_evaluation.py
```

---

## ⚙️ Configuration Reference (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key (required) |
| `GEMINI_API_KEY` | — | Gemini API key (for LLM_PROVIDER=gemini) |
| `LLM_PROVIDER` | `groq` | `groq` or `gemini` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model to use |
| `CHUNK_SIZE` | `500` | Target tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |
| `SIMILARITY_THRESHOLD` | `0.35` | Min cosine sim to return an answer |
| `UPLOAD_SECRET` | — | Secret for `X-Upload-Secret` header |
| `MAX_FILE_SIZE_MB` | `20` | Maximum PDF upload size |
| `RATE_LIMIT_PER_HOUR` | `20` | API requests per IP per hour |
| `ALLOWED_ORIGINS` | `*` | CORS allowed origins (restrict in prod) |
| `BACKEND_URL` | `http://localhost:8000` | FastAPI URL (used by Streamlit) |

---

## 🚀 Deployment

See `Dockerfile` and `render.yaml` for containerized deployment. The Streamlit frontend can be deployed to **Streamlit Community Cloud** for free.
#   c h a t - w i t h - y o u r - p d f  
 