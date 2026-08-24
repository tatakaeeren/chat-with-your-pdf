"""Streamlit frontend for 'Chat with Your Notes' RAG application.

Features:
- Sidebar: session management, PDF upload with secret header, document list
- Main area: multi-turn chat interface with streaming-style display
- Source expander per answer: chunk text, filename, page, similarity score
- Loading states and error handling for uploads and query failures
- API keys are NEVER loaded here — all calls go to the FastAPI backend only
"""

import os
import time
import json
import requests
import streamlit as st
from pathlib import Path
from typing import Optional

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with Your Notes",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Backend URL ────────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* Dark glassmorphism background */
  .stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
  }

  /* Main card */
  .main-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
  }

  /* Chat message bubbles */
  .user-bubble {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    max-width: 85%;
    margin-left: auto;
    box-shadow: 0 4px 15px rgba(102,126,234,0.3);
  }

  .assistant-bubble {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    color: #e8e8f0;
    border-radius: 18px 18px 18px 4px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    max-width: 85%;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
  }

  /* Source chip */
  .source-chip {
    display: inline-block;
    background: rgba(102,126,234,0.2);
    border: 1px solid rgba(102,126,234,0.4);
    color: #a5b4fc;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    margin: 2px;
  }

  /* Score badge */
  .score-badge {
    display: inline-block;
    background: rgba(52,211,153,0.15);
    border: 1px solid rgba(52,211,153,0.3);
    color: #6ee7b7;
    border-radius: 8px;
    padding: 1px 8px;
    font-size: 0.72rem;
    font-weight: 600;
  }

  /* Upload area */
  .upload-header {
    color: #a5b4fc;
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 0.5rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  /* Session ID display */
  .session-tag {
    background: rgba(102,126,234,0.15);
    border: 1px solid rgba(102,126,234,0.3);
    border-radius: 8px;
    padding: 0.4rem 0.8rem;
    font-family: monospace;
    font-size: 0.75rem;
    color: #c7d2fe;
    word-break: break-all;
  }

  /* Header gradient text */
  .gradient-title {
    background: linear-gradient(135deg, #667eea, #a78bfa, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
  }

  /* Sidebar styling */
  [data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.8) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  /* Input styling */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: white !important;
  }

  /* Button styling */
  .stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
  }
  .stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(102,126,234,0.4) !important;
  }

  /* Success/error messages */
  .stSuccess {
    background: rgba(52,211,153,0.1) !important;
    border: 1px solid rgba(52,211,153,0.3) !important;
    border-radius: 10px !important;
  }
  .stError {
    background: rgba(239,68,68,0.1) !important;
    border: 1px solid rgba(239,68,68,0.3) !important;
    border-radius: 10px !important;
  }

  /* Divider */
  hr {
    border-color: rgba(255,255,255,0.1) !important;
  }

  /* Expander */
  .streamlit-expanderHeader {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 8px !important;
    color: #a5b4fc !important;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "session_id": None,
        "messages": [],          # [{role, content, sources, top_score}]
        "uploaded_docs": [],
        "upload_secret": "",
        "error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── API helpers ────────────────────────────────────────────────────────────────
def _api(method: str, path: str, **kwargs) -> Optional[dict]:
    """Make an API call to the backend. Returns parsed JSON or None on error."""
    try:
        url = f"{BACKEND_URL}{path}"
        resp = getattr(requests, method)(url, timeout=120, **kwargs)
        if resp.status_code in (200, 201):
            return resp.json()
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            st.session_state["error"] = f"API error {resp.status_code}: {detail}"
            return None
    except requests.exceptions.ConnectionError:
        st.session_state["error"] = (
            "Cannot connect to the backend. Make sure the FastAPI server is running on "
            f"{BACKEND_URL}."
        )
        return None
    except Exception as exc:
        st.session_state["error"] = f"Unexpected error: {exc}"
        return None


def create_session() -> Optional[str]:
    result = _api("post", "/sessions")
    return result["session_id"] if result else None


def upload_pdf(file_bytes: bytes, filename: str, session_id: str, secret: str) -> Optional[dict]:
    return _api(
        "post", "/upload",
        files={"file": (filename, file_bytes, "application/pdf")},
        headers={"X-Session-Id": session_id, "X-Upload-Secret": secret},
    )


def query_rag(session_id: str, question: str, history: list, use_reranker: bool) -> Optional[dict]:
    return _api(
        "post", "/query",
        json={
            "session_id": session_id,
            "question": question,
            "top_k": 10 if use_reranker else 5,
            "use_reranker": use_reranker,
            "conversation_history": history,
        },
    )


def list_docs(session_id: str) -> list:
    result = _api("get", f"/sessions/{session_id}/docs")
    return result.get("documents", []) if result else []


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="gradient-title" style="font-size:1.4rem;">📚 Chat with Notes</p>', unsafe_allow_html=True)
    st.markdown("*RAG-powered document QA — 100% free & local embeddings*")
    st.divider()

    # Session management
    st.markdown('<p class="upload-header">Session</p>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        if st.session_state["session_id"]:
            st.markdown(
                f'<div class="session-tag">{st.session_state["session_id"][:18]}...</div>',
                unsafe_allow_html=True,
            )
    with col2:
        if st.button("New", key="new_session_btn", help="Start a fresh session"):
            st.session_state["session_id"] = None
            st.session_state["messages"] = []
            st.session_state["uploaded_docs"] = []
            st.session_state["error"] = None
            st.rerun()

    if not st.session_state["session_id"]:
        with st.spinner("Creating session..."):
            sid = create_session()
            if sid:
                st.session_state["session_id"] = sid
                st.rerun()

    st.divider()

    # Upload secret
    st.markdown('<p class="upload-header">Upload Secret</p>', unsafe_allow_html=True)
    secret = st.text_input(
        "X-Upload-Secret",
        type="password",
        key="secret_input",
        label_visibility="collapsed",
        placeholder="Enter upload secret...",
    )
    st.session_state["upload_secret"] = secret

    st.divider()

    # PDF upload
    st.markdown('<p class="upload-header">Upload PDFs</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop a PDF here",
        type=["pdf"],
        label_visibility="collapsed",
        key="pdf_uploader",
    )

    if uploaded_file and st.session_state["session_id"]:
        if st.button("Ingest Document", key="ingest_btn", use_container_width=True):
            if not st.session_state["upload_secret"]:
                st.error("Please enter the upload secret above.")
            else:
                with st.spinner(f"Parsing and embedding '{uploaded_file.name}'..."):
                    result = upload_pdf(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                        st.session_state["session_id"],
                        st.session_state["upload_secret"],
                    )
                if result:
                    st.success(
                        f"Indexed **{result['filename']}** — "
                        f"{result['chunks_inserted']} chunks added."
                    )
                    st.session_state["uploaded_docs"] = list_docs(
                        st.session_state["session_id"]
                    )

    st.divider()

    # Uploaded documents list
    st.markdown('<p class="upload-header">Indexed Documents</p>', unsafe_allow_html=True)
    if st.session_state["session_id"]:
        if not st.session_state["uploaded_docs"]:
            st.session_state["uploaded_docs"] = list_docs(st.session_state["session_id"])

    if st.session_state["uploaded_docs"]:
        for doc in st.session_state["uploaded_docs"]:
            st.markdown(f"📄 `{doc}`")
    else:
        st.caption("No documents uploaded yet.")

    st.divider()

    # Settings
    st.markdown('<p class="upload-header">Settings</p>', unsafe_allow_html=True)
    use_reranker = st.toggle("Cross-encoder re-ranking", value=False,
                              help="Retrieve 10 chunks, re-rank to top 3 for higher precision")


# ── Main chat area ─────────────────────────────────────────────────────────────
st.markdown(
    '<div class="gradient-title">Chat with Your Notes</div>'
    '<p style="color:#94a3b8; margin-top:-0.5rem; margin-bottom:1.5rem;">'
    'Upload your PDFs and ask anything — grounded answers with citations, zero hallucination.</p>',
    unsafe_allow_html=True,
)

# Error banner
if st.session_state["error"]:
    st.error(st.session_state["error"])
    if st.button("Dismiss", key="dismiss_error"):
        st.session_state["error"] = None
        st.rerun()

# Chat history display
chat_container = st.container()
with chat_container:
    for i, msg in enumerate(st.session_state["messages"]):
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            st.markdown(
                f'<div class="user-bubble">🧑 {content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="assistant-bubble">🤖 {content}</div>',
                unsafe_allow_html=True,
            )
            # Sources panel
            sources = msg.get("sources", [])
            top_score = msg.get("top_score", 0)
            below_threshold = msg.get("below_threshold", False)

            if sources and not below_threshold:
                with st.expander(
                    f"📎 {len(sources)} source{'s' if len(sources) > 1 else ''} "
                    f"retrieved (top score: {top_score:.3f})",
                    expanded=False,
                ):
                    for j, src in enumerate(sources, 1):
                        st.markdown(
                            f'<span class="source-chip">📄 {src["source_filename"]}</span>'
                            f'<span class="source-chip">p.{src["page_number"]}</span>'
                            f'<span class="score-badge">score: {src["score"]:.3f}</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(f'"{src["text"][:300]}{"..." if len(src["text"]) > 300 else ""}"')
                        if j < len(sources):
                            st.divider()

# ── Chat input ─────────────────────────────────────────────────────────────────
if not st.session_state["session_id"]:
    st.info("Creating your session... please wait.")
elif not st.session_state["uploaded_docs"]:
    st.info("Upload at least one PDF document in the sidebar to start chatting.")
else:
    question = st.chat_input(
        "Ask a question about your documents...",
        key="chat_input",
    )

    if question:
        # Append user message
        st.session_state["messages"].append({"role": "user", "content": question})

        # Build conversation history for multi-turn
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"][:-1]  # Exclude the just-added message
            if m["role"] in ("user", "assistant")
        ][-8:]  # Last 4 turns

        # Query the backend
        with st.spinner("Thinking..."):
            result = query_rag(
                st.session_state["session_id"],
                question,
                history,
                use_reranker,
            )

        if result:
            st.session_state["messages"].append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "top_score": result.get("top_score", 0),
                "below_threshold": result.get("below_threshold", False),
            })
        else:
            st.session_state["messages"].append({
                "role": "assistant",
                "content": "Sorry, I encountered an error retrieving an answer. Please try again.",
                "sources": [],
                "top_score": 0,
                "below_threshold": True,
            })

        st.rerun()
