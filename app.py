import io
import csv
import os
import time
import uuid
import tempfile
from pathlib import Path
from datetime import datetime
import streamlit as st
from rag_engine import (
    ingest_study_file,
    stream_question,
    stream_visual_question,
    evaluate_faithfulness,
    generate_study_deck,
    generate_study_roadmap,
    evaluate_feynman_explanation,
    load_manifest,
    cleanup_stale_sessions,
    DB_DIR,
)

st.set_page_config(
    page_title="Atelier Study — Hybrid RAG Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer, header [data-testid="stToolbar"] {
    visibility: hidden;
}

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
""",
    unsafe_allow_html=True,
)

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


if "chat_threads" not in st.session_state or not st.session_state.chat_threads:
    first_thread = _create_thread_dict("New Chat")
    st.session_state.chat_threads = {first_thread["id"]: first_thread}
    st.session_state.active_thread_id = first_thread["id"]

if st.session_state.active_thread_id not in st.session_state.chat_threads:
    st.session_state.active_thread_id = next(iter(st.session_state.chat_threads.keys()))


def start_new_chat():
    current = st.session_state.chat_threads[st.session_state.active_thread_id]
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


if "session_db_dir" not in st.session_state:
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))

if "session_images" not in st.session_state:
    st.session_state.session_images = {}

active_db_dir = st.session_state.session_db_dir
os.makedirs(active_db_dir, exist_ok=True)
cleanup_stale_sessions(base_dir=DB_DIR, max_age_hours=6.0, exclude_dir=active_db_dir)


def process_uploaded_files(files):
    """Quietly indexes uploaded PDFs and pictures without auto-posting into the chat."""
    with st.spinner("Checking SHA-256 & indexing..."):
        for uploaded_file in files:
            file_bytes = uploaded_file.read()
            suffix = Path(uploaded_file.name).suffix.lower() or ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                res = ingest_study_file(
                    tmp_path,
                    file_bytes=file_bytes,
                    source_name=uploaded_file.name,
                    db_dir=active_db_dir,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                mime_map = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }
                st.session_state.session_images[uploaded_file.name] = {
                    "name": uploaded_file.name,
                    "bytes": file_bytes,
                    "mime": mime_map.get(suffix, "image/png"),
                }

            if res["status"] == "duplicate":
                st.toast(f"Skipped duplicate: {uploaded_file.name}")
            elif res["status"] == "empty":
                st.warning(f"No readable content found in {uploaded_file.name}.")
            else:
                vision_tag
