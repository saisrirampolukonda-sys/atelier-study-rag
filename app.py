import os
import time
import uuid
import inspect
import tempfile
from datetime import datetime
import streamlit as st
import rag_engine
from rag_engine import (
    ingest_pdf,
    stream_question,
    evaluate_faithfulness,
    generate_study_deck,
    generate_study_roadmap,
    evaluate_feynman_explanation,
    load_manifest,
    DB_DIR,
)

st.set_page_config(
    page_title="Atelier Study — Hybrid RAG Studio",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer, header [data-testid="stToolbar"] {
    visibility: hidden;
}

/* Keep top-left sidebar toggle button clearly visible on dark & mobile screens */
header[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stSidebarCollapsedControl"] {
    background-color: rgba(128, 128, 128, 0.22) !important;
    border: 1px solid rgba(128, 128, 128, 0.35) !important;
    border-radius: 8px !important;
    margin: 6px !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 980px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.15);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.6rem;
}

.workspace-title {
    font-size: 1.8rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin-bottom: 0.15rem;
}

.workspace-subtitle {
    font-size: 0.9rem;
    opacity: 0.65;
    margin-bottom: 1.1rem;
}

.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.55;
    margin-top: 1.1rem;
    margin-bottom: 0.45rem;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.85rem;
    padding: 0.48rem 0.9rem;
    border: 1px solid rgba(128, 128, 128, 0.22);
    transition: all 0.15s ease;
}

.stButton > button:hover {
    border-color: #2563EB;
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 1.3rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.18);
}

.stTabs [data-baseweb="tab"] {
    padding: 0.6rem 0.15rem;
    font-weight: 500;
    font-size: 0.9rem;
}

[data-testid="stChatMessage"] {
    background-color: transparent;
    padding: 1rem 0.2rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.1);
}

.flashcard-surface {
    border: 1px solid rgba(128, 128, 128, 0.2);
    border-radius: 16px;
    padding: 3rem 2.5rem;
    min-height: 230px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.04);
    margin: 1rem 0 1.25rem 0;
}

.flashcard-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    opacity: 0.5;
    margin-bottom: 0.9rem;
}

.flashcard-body {
    font-size: 1.16rem;
    line-height: 1.6;
    font-weight: 500;
}

.roadmap-card {
    border: 1px solid rgba(128, 128, 128, 0.18);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.6rem;
}

.doc-pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    padding: 0.22rem 0.58rem;
    border-radius: 6px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    margin: 0.2rem 0.25rem 0.2rem 0;
}
</style>
""", unsafe_allow_html=True)

defaults = {
    "quiz_data": [],
    "quiz_submitted": False,
    "flashcards": [],
    "card_index": 0,
    "show_back": False,
    "roadmap": None,
    "feynman_result": None,
    "telemetry_logs": [],
    "uploader_key": 0,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _create_thread_dict(title: str = "New Chat") -> dict:
    return {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "created_at": datetime.now().strftime("%H:%M"),
        "messages": [],
    }


# --- MULTI-THREAD CHAT HISTORY STATE (PER-USER ISOLATED) ---
if "chat_threads" not in st.session_state or not st.session_state.chat_threads:
    first_thread = _create_thread_dict("New Chat")
    st.session_state.chat_threads = {first_thread["id"]: first_thread}
    st.session_state.active_thread_id = first_thread["id"]

if st.session_state.active_thread_id not in st.session_state.chat_threads:
    st.session_state.active_thread_id = next(iter(st.session_state.chat_threads.keys()))


def start_new_chat():
    """Creates a new conversation thread while keeping existing threads in history."""
    current = st.session_state.chat_threads[st.session_state.active_thread_id]
    # Reuse current thread if it is already empty
    if not current["messages"]:
        return
    new_thread = _create_thread_dict("New Chat")
    st.session_state.chat_threads[new_thread["id"]] = new_thread
    st.session_state.active_thread_id = new_thread["id"]


def switch_chat_thread(thread_id: str):
    if thread_id in st.session_state.chat_threads:
        st.session_state.active_thread_id = thread_id


def delete_chat_thread(thread_id: str):
    if thread_id in st.session_state.chat_threads:
        del st.session_state.chat_threads[thread_id]
    if not st.session_state.chat_threads:
        fresh = _create_thread_dict("New Chat")
        st.session_state.chat_threads = {fresh["id"]: fresh}
        st.session_state.active_thread_id = fresh["id"]
    elif st.session_state.active_thread_id == thread_id:
        st.session_state.active_thread_id = list(st.session_state.chat_threads.keys())[-1]


# --- PRIVATE PER-USER SESSION DATABASE DIRECTORY ---
if "session_db_dir" not in st.session_state:
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))

active_db_dir = st.session_state.session_db_dir
os.makedirs(active_db_dir, exist_ok=True)
rag_engine.DB_DIR = active_db_dir


def call_with_session_db(fn, *args, **kwargs):
    """Safely routes rag_engine calls to the current user's isolated DB folder."""
    rag_engine.DB_DIR = active_db_dir
    sig = inspect.signature(fn)
    if "db_dir" in sig.parameters:
        kwargs["db_dir"] = active_db_dir
    return fn(*args, **kwargs)


def process_uploaded_pdfs(files):
    with st.spinner("Running SHA-256 check & vectorizing..."):
        for uploaded_file in files:
            file_bytes = uploaded_file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                res = call_with_session_db(
                    ingest_pdf,
                    tmp_path,
                    file_bytes=file_bytes,
                    source_name=uploaded_file.name,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            if res["status"] == "duplicate":
                st.toast(f"Skipped duplicate: {uploaded_file.name}")
            else:
                st.toast(f"Indexed {uploaded_file.name} ({res['chunks']} chunks in {res['latency_ms']} ms)")
        st.session_state.uploader_key += 1
        st.rerun()


def reset_entire_library():
    """Rotates to a clean session folder and resets chat threads without deleting open SQLite handles."""
    next_uploader_key = st.session_state.uploader_key + 1
    for key, val in defaults.items():
        st.session_state[key] = [] if isinstance(val, list) else val
    fresh = _create_thread_dict("New Chat")
    st.session_state.chat_threads = {fresh["id"]: fresh}
    st.session_state.active_thread_id = fresh["id"]
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))
    st.session_state.uploader_key = next_uploader_key
    st.rerun()


manifest = call_with_session_db(load_manifest)
indexed_files = {info["source_file"]: info for info in manifest.values()}
active_thread = st.session_state.chat_threads[st.session_state.active_thread_id]
active_messages = active_thread["messages"]

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### Atelier Study")
    st.caption("Hybrid RAG (BM25 + ONNX MiniLM) with RRF · Private Session")

    # --- CHAT HISTORY & NEW CHAT IN SIDEBAR ---
    st.markdown('<div class="section-label">Conversations</div>', unsafe_allow_html=True)
    if st.button("+ New Chat", key="sidebar_new_chat", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    thread_ids_newest_first = list(reversed(list(st.session_state.chat_threads.keys())))
    for tid in thread_ids_newest_first:
        t_obj = st.session_state.chat_threads[tid]
        is_current = (tid == st.session_state.active_thread_id)
        label = f"{'● ' if is_current else ''}{t_obj['title']} ({t_obj['created_at']})"
        t_col1, t_col2 = st.columns([5, 1])
        with t_col1:
            if st.button(label, key=f"side_thread_{tid}", use_container_width=True):
                switch_chat_thread(tid)
                st.rerun()
        with t_col2:
            if len(st.session_state.chat_threads) > 1:
                if st.button("✕", key=f"del_thread_{tid}", help="Delete chat"):
                    delete_chat_thread(tid)
                    st.rerun()

    st.markdown('<div class="section-label">Materials</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"pdf_uploader_{st.session_state.uploader_key}"
    )

    if uploaded_files and st.button("Index Selected PDFs", use_container_width=True, type="primary"):
        process_uploaded_pdfs(uploaded_files)

    if indexed_files:
        pills_html = "".join(
            f'<span class="doc-pill">{name} ({info["pages"]}p)</span>'
            for name, info in indexed_files.items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Active Scope</div>', unsafe_allow_html=True)
    scope_options = ["All Documents"] + list(indexed_files.keys())
    selected_file = st.selectbox("Filter context", scope_options, label_visibility="collapsed")

    st.markdown('<div class="section-label">Response Depth</div>', unsafe_allow_html=True)
    depth = st.segmented_control(
        "Depth",
        ["Concise", "Balanced", "Deep Dive"],
        default="Balanced",
        label_visibility="collapsed"
    ) or "Balanced"

  st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
