# 📚 Chat with Your Notes — Full-Stack RAG Application

> A zero-cost, local-first RAG (Retrieval-Augmented Generation) application that lets you upload PDF notes and chat with them securely using local embeddings and free-tier LLM APIs.

---

## ✨ Features & Highlights

- 🔒 **100% Free & Local Embeddings**: Uses `all-MiniLM-L6-v2` locally — zero embedding costs and complete privacy.
- ⚡ **Free-Tier LLM APIs**: Powered by Groq (`openai/gpt-oss-20b`) and Google Gemini (`gemini-1.5-flash`).
- 📌 **Accurate Inline Citations**: Every claim includes source attribution: `[source: filename, page N]`.
- 🛡️ **Zero Hallucination Guardrails**: Responds with *"I don't know based on the provided documents."* when questions fall outside context.
- 🔄 **Multi-Turn Conversation Memory**: Automatically rephrases follow-up questions using prior turn context.
- 🎯 **Cross-Encoder Re-Ranking**: Uses `ms-marco-MiniLM-L-6-v2` to re-rank vector search results for higher precision.
- 🛡️ **Production Security**: Magic byte file validation, 20MB file caps, prompt injection tags, path traversal defense, rate limiting, and write-access secret key.

---

## 🚀 How to Run the Project

### Prerequisites
- **Python 3.11+**
- **Groq API Key** (Free): [Get Groq Key](https://console.groq.com)
- *(Optional)* **Gemini API Key** (Free): [Get Gemini Key](https://aistudio.google.com)

---

### Step 1: Install Dependencies
Open your terminal and run:
```bash
cd rag-chat-pdfs
pip install -r requirements.txt
```

---

### Step 2: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Open `.env` and add your API key and secret:
```ini
GROQ_API_KEY=gsk_your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-20b
UPLOAD_SECRET=supersecretkey123
```

---

### Step 3: Start the Backend Server (Terminal 1)
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
*The FastAPI backend will start listening at `http://localhost:8000`.*

---

### Step 4: Start the Web UI (Terminal 2)
Open a **new terminal window** and run:
```bash
streamlit run frontend/app.py
```
*The Streamlit web interface will open automatically in your browser at `http://localhost:8501`.*

---

## 🖥️ How to Use the Application

1. **Open the Web UI**: Go to `http://localhost:8501`.
2. **Enter Upload Secret**: In the left sidebar, enter your secret password (`supersecretkey123`).
3. **Upload Your PDF**: Click **Browse files** in the sidebar, select any PDF document (up to 20MB), and click **Ingest Document**.
4. **Ask Questions**: Type any question in the chat box at the bottom (e.g., *"What is machine learning?"*).
5. **Inspect Citations**: Click the **📎 Sources retrieved** expander under any answer to inspect exact page numbers, similarity scores, and text passages.
6. **Out-of-Scope Test**: Ask a question not in your PDF (e.g. *"What is the capital of France?"*). The system will safely respond with *"I don't know based on the provided documents."*

---

## 🏗️ System Architecture

```mermaid
graph TD
    User([User Browser]) -->|HTTPS| ST[Streamlit Frontend<br/>frontend/app.py]
    ST -->|REST API| FA[FastAPI Backend<br/>backend/main.py]

    subgraph Security Layer
        FA --> SL[security.py<br/>Magic Bytes ∙ Size Cap<br/>Path Traversal ∙ Rate Limit<br/>Session Ownership ∙ Secret]
    end

    SL --> ING[ingestion.py<br/>pdfplumber Page Extraction]
    ING --> CHK[chunking.py<br/>tiktoken ~500 Tokens + Overlap]
    CHK --> DDP[SHA-256 Deduplication]
    DDP --> EMB[embeddings.py<br/>all-MiniLM-L6-v2 Local Model]
    EMB --> VDB[(ChromaDB<br/>data/chroma_db Persistent Vector Store)]

    FA --> RAG[rag_chain.py<br/>Retrieve → Rewrite → Prompt → Generate]
    RAG --> VDB
    VDB --> RNK[rerank.py<br/>ms-marco Cross-Encoder]
    RNK --> LLM[llm_provider.py<br/>Groq / Gemini Free LLMs]
    LLM --> RESP[Answer + Citations / Fallback]

    style ST fill:#667eea,color:#fff
    style FA fill:#764ba2,color:#fff
    style VDB fill:#2d3748,color:#fff
    style LLM fill:#ec4899,color:#fff
```

---

## 📂 Project Directory Structure

```
rag-chat-pdfs/
├── backend/
│   ├── main.py          # FastAPI application & endpoints (/sessions, /upload, /query)
│   ├── security.py      # Security checks: file magic, size caps, rate limits, secret gate
│   ├── ingestion.py     # PDF text extraction (pdfplumber)
│   ├── chunking.py      # Token-aware chunking (tiktoken, 500 tokens, 50 overlap)
│   ├── embeddings.py    # Local sentence-transformers wrapper (all-MiniLM-L6-v2)
│   ├── vectorstore.py   # ChromaDB persistent store with session isolation
│   ├── rag_chain.py     # Context retrieval, prompt construction, and generation
│   ├── llm_provider.py  # LLM abstraction for Groq and Gemini free tier
│   └── rerank.py        # Cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2)
├── frontend/
│   └── app.py           # Streamlit dark glassmorphism web UI
├── tests/
│   ├── test_chunking.py    # 12 unit tests
│   ├── test_retrieval.py   # 12 unit tests
│   ├── test_security.py    # 29 unit tests
│   ├── test_phase4.py      # End-to-end RAG Q&A test
│   ├── test_phase7.py      # FastAPI smoke test
│   └── test_evaluation.py  # 18-question evaluation benchmark
├── .env.example         # Environment template (safe for Git)
├── .gitignore            # Git exclusion rules
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container build specification
├── render.yaml           # Render deployment configuration
├── LICENSE               # MIT License
└── README.md             # Project documentation
```

---

## 🔒 Security Hardening Matrix

| Threat / Risk | Defense Mechanism | Implemented In |
|---------------|-------------------|----------------|
| **Malicious File Upload** | Magic byte validation (`%PDF-`) & 20MB file cap before parsing | `backend/security.py` |
| **Prompt Injection** | Context wrapped in `<context>...</context>` XML tags; system instruction forces data-only treatment | `backend/rag_chain.py` |
| **Path Traversal** | Client filenames stripped; internal UUID4 filenames used for storage | `backend/security.py` |
| **Session Hijacking** | Server-generated UUID4 session IDs; session ownership enforced per call | `backend/security.py` |
| **Quota Exhaustion** | Rate limiting per IP via `slowapi` (20 queries/hour) | `backend/main.py` |
| **API Key Exposure** | Keys stored server-side only in `.env`; zero client exposure | `backend/llm_provider.py` |
| **Write Access Abuse** | `X-Upload-Secret` header check on upload endpoint | `backend/security.py` |

---

## ⚙️ Configuration Reference (`.env`)

| Environment Variable | Default Value | Description |
|----------------------|---------------|-------------|
| `GROQ_API_KEY` | — | Groq API Key *(Required)* |
| `GEMINI_API_KEY` | — | Gemini API Key *(Optional)* |
| `LLM_PROVIDER` | `groq` | Provider selector: `groq` or `gemini` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model identifier |
| `CHUNK_SIZE` | `500` | Target tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between consecutive chunks |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine similarity required to answer |
| `UPLOAD_SECRET` | `supersecretkey123` | Security key required for uploading PDFs |
| `MAX_FILE_SIZE_MB` | `20` | Maximum PDF file upload size in MB |
| `RATE_LIMIT_PER_HOUR` | `20` | Maximum queries allowed per IP per hour |
| `BACKEND_URL` | `http://localhost:8000` | FastAPI server URL used by Streamlit |

---

## 🧪 Running Tests & Benchmarks

Run the complete automated test suite (53 unit tests + 18-question evaluation benchmark):

```bash
# Run unit & security test suite (53 passed)
python -m pytest tests/ -v -m "not integration"

# Run full RAG evaluation benchmark (18 QA pairs, 100% pass rate)
python tests/test_evaluation.py
```

---

## 📄 License

Distributed under the [MIT License](file:///d:/Anitigravity/Antigravity/resources/rag-chat-pdfs/LICENSE).