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
    evaluate_faithfulness,
    generate_study_deck,import io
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


# --- MULTI-THREAD CHAT HISTORY STATE ---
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


# --- PRIVATE PER-USER SESSION DATABASE + IMAGE MEMORY + AUTO-CLEANUP ---
if "session_db_dir" not in st.session_state:
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))

if "session_images" not in st.session_state:
    st.session_state.session_images = {}

active_db_dir = st.session_state.session_db_dir
os.makedirs(active_db_dir, exist_ok=True)
cleanup_stale_sessions(base_dir=DB_DIR, max_age_hours=6.0, exclude_dir=active_db_dir)


def process_uploaded_files(files):
    thread = st.session_state.chat_threads[st.session_state.active_thread_id]
    with st.spinner("Analyzing visuals, checking SHA-256, & indexing..."):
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
                vision_tag = " · Vision" if res.get("vision_used") else ""
                st.toast(
                    f"Indexed {uploaded_file.name} ({res['chunks']} chunks{vision_tag} in {res['latency_ms']} ms)"
                )

                if res.get("vision_summary"):
                    if not thread["messages"]:
                        thread["title"] = f"Image: {uploaded_file.name[:24]}"
                    user_msg = {
                        "role": "user",
                        "content": f"Analyze this uploaded picture: **{uploaded_file.name}**",
                    }
                    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                        user_msg["image_bytes"] = file_bytes
                    thread["messages"].append(user_msg)
                    thread["messages"].append(
                        {
                            "role": "assistant",
                            "content": f"### Visual Breakdown: `{uploaded_file.name}`\n\n{res['vision_summary']}",
                        }
                    )

        st.session_state.uploader_key += 1
        st.rerun()


def reset_entire_library():
    next_uploader_key = st.session_state.uploader_key + 1
    for key, val in defaults.items():
        st.session_state[key] = [] if isinstance(val, list) else val
    fresh = _create_thread_dict("New Chat")
    st.session_state.chat_threads = {fresh["id"]: fresh}
    st.session_state.active_thread_id = fresh["id"]
    st.session_state.session_images = {}
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))
    st.session_state.uploader_key = next_uploader_key
    st.rerun()


manifest = load_manifest(db_dir=active_db_dir)
indexed_files = {info["source_file"]: info for info in manifest.values()}
active_thread = st.session_state.chat_threads[st.session_state.active_thread_id]
active_messages = active_thread["messages"]

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### Atelier Study")
    st.caption("Hybrid RAG + Groq Vision · Private Session")

    st.markdown('<div class="section-label">Conversations</div>', unsafe_allow_html=True)
    if st.button("+ New Chat", key="sidebar_new_chat", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    thread_ids_newest_first = list(reversed(list(st.session_state.chat_threads.keys())))
    for tid in thread_ids_newest_first:
        t_obj = st.session_state.chat_threads[tid]
        is_current = tid == st.session_state.active_thread_id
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
        "Drop PDFs or Pictures",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )

    if uploaded_files and st.button("Index Selected Files", use_container_width=True, type="primary"):
        process_uploaded_files(uploaded_files)

    if indexed_files:
        pills_html = "".join(
            f'<span class="doc-pill">{name} ({info["pages"]}p{"·Vision" if info.get("vision_used") else ""})</span>'
            for name, info in indexed_files.items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Active Scope</div>', unsafe_allow_html=True)
    scope_options = ["All Documents"] + list(indexed_files.keys())
    selected_file = st.selectbox("Filter context", scope_options, label_visibility="collapsed")

    st.markdown('<div class="section-label">Response Depth</div>', unsafe_allow_html=True)
    depth = (
        st.segmented_control(
            "Depth",
            ["Concise", "Balanced", "Deep Dive"],
            default="Balanced",
            label_visibility="collapsed",
        )
        or "Balanced"
    )

    st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
    if active_messages:
        report_lines = [
            f"# {active_thread['title']}\nExported {datetime.now().strftime('%B %d, %Y at %H:%M')}\n",
            "---\n",
        ]
        for msg in active_messages:
            role_label = "Question" if msg["role"] == "user" else "Notes"
            report_lines.append(f"### {role_label}\n{msg['content']}\n")

        st.download_button(
            label="Export Current Chat (.md)",
            data="\n".join(report_lines),
            file_name="study_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Clear Chat", use_container_width=True):
            active_thread["messages"] = []
            active_thread["title"] = "New Chat"
            st.rerun()
    with c2:
        if indexed_files and st.button("Reset Library", use_container_width=True):
            reset_entire_library()

# --- HEADER ---
total_docs = len(indexed_files)
total_passages = sum(v["chunks"] for v in indexed_files.values())

st.markdown('<div class="workspace-title">Course Notebook</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="workspace-subtitle">Scope: {selected_file} &nbsp;·&nbsp; '
    f'{total_docs} document(s) &nbsp;·&nbsp; {total_passages} indexed passages &nbsp;·&nbsp; Hybrid RRF + Vision</div>',
    unsafe_allow_html=True,
)

# --- INLINE UPLOAD BAR (PDFs + DIAGRAMS + PHOTOS) ---
with st.expander("Upload & Analyze PDFs, Diagrams, or Pictures", expanded=(total_docs == 0)):
    inline_files = st.file_uploader(
        "Upload PDF lecture notes, diagrams, charts, or photos",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key=f"inline_pdf_uploader_{st.session_state.uploader_key}",
    )
    u_col1, u_col2 = st.columns([3, 1])
    with u_col1:
        if inline_files and st.button(
            "Analyze & Index Files",
            key="inline_index_btn",
            use_container_width=True,
            type="primary",
        ):
            process_uploaded_files(inline_files)
    with u_col2:
        if indexed_files and st.button(
            "Reset Library",
            key="inline_reset_btn",
            use_container_width=True,
        ):
            reset_entire_library()

    if indexed_files:
        pills_html = "".join(
            f'<span class="doc-pill">{name} ({info["pages"]}p{"·Vision" if info.get("vision_used") else ""})</span>'
            for name, info in indexed_files.items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

tab_chat, tab_plan, tab_feynman, tab_quiz, tab_cards, tab_eval = st.tabs(
    [
        "Dialogue",
        "Study Plan",
        "Feynman Check",
        "Self-Assessment",
        "Flashcards",
        "System & Eval",
    ]
)

# --- TAB 1: DIALOGUE ---
with tab_chat:
    h_col1, h_col2 = st.columns([3.2, 1.3])
    with h_col1:
        ordered_ids = list(reversed(list(st.session_state.chat_threads.keys())))
        current_idx = ordered_ids.index(st.session_state.active_thread_id)
        chosen_tid = st.selectbox(
            "Chat History",
            options=ordered_ids,
            index=current_idx,
            format_func=lambda tid: (
                f"{st.session_state.chat_threads[tid]['title']} "
                f"({len(st.session_state.chat_threads[tid]['messages']) // 2} Q&A · "
                f"{st.session_state.chat_threads[tid]['created_at']})"
            ),
            label_visibility="collapsed",
            key="dialogue_thread_selector",
        )
        if chosen_tid != st.session_state.active_thread_id:
            switch_chat_thread(chosen_tid)
            st.rerun()
    with h_col2:
        if st.button("+ New Chat", key="dialogue_new_chat_btn", use_container_width=True):
            start_new_chat()
            st.rerun()

    if indexed_files and not active_messages:
        st.markdown('<div class="section-label">Suggested Starting Points</div>', unsafe_allow_html=True)
        q_cols = st.columns(3)
        quick_prompts = [
            "Outline the core themes and structure of these notes.",
            "Extract key definitions, formulas, and rules.",
            "Break down the most complex topic step by step.",
        ]
        for idx, qp in enumerate(quick_prompts):
            if q_cols[idx].button(qp, use_container_width=True):
                st.session_state.pending_prompt = qp
                st.rerun()

    for msg in active_messages:
        with st.chat_message(msg["role"]):
            if msg.get("image_bytes"):
                st.image(msg["image_bytes"], width=360)
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("Source passages"):
                    for i, doc in enumerate(msg["sources"], 1):
                        src = doc.metadata.get("source_file", "Document")
                        pg = doc.metadata.get("page", 0) + 1
                        st.caption(f"{i}. {src} — Page {pg}")
                        st.markdown(f"> {doc.page_content}")

    user_input = st.chat_input("Ask what is in the picture or ask a question about your notes...")
    active_prompt = st.session_state.pop("pending_prompt", None) or user_input

    if active_prompt:
        if not indexed_files:
            st.info("Upload and index a PDF or picture in the box above to begin.")
        else:
            if not active_messages:
                short_title = active_prompt.strip().replace("\n", " ")
                active_thread["title"] = (
                    (short_title[:34] + "...") if len(short_title) > 34 else short_title
                )

            active_messages.append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                t_gen_start = time.perf_counter()

                # Route directly to Groq Vision with real image pixels whenever an image is active or referenced
                target_images = []
                if selected_file in st.session_state.session_images:
                    target_images = [st.session_state.session_images[selected_file]]
                elif st.session_state.session_images and selected_file == "All Documents":
                    visual_keywords = (
                        "pic", "picture", "image", "photo", "diagram", "figure",
                        "graph", "chart", "drawing", "shown", "look", "see", "scene", "object"
                    )
                    if len(indexed_files) == len(st.session_state.session_images) or any(
                        w in active_prompt.lower() for w in visual_keywords
                    ):
                        target_images = list(st.session_state.session_images.values())[-2:]

                if target_images:
                    stream, sources, telemetry = stream_visual_question(
                        active_prompt,
                        image_items=target_images,
                        chat_history=active_messages[:-1],
                        selected_file=selected_file,
                        depth=depth,
                        db_dir=active_db_dir,
                    )
                else:
                    stream, sources, telemetry = stream_question(
                        active_prompt,
                        chat_history=active_messages[:-1],
                        selected_file=selected_file,
                        depth=depth,
                        db_dir=active_db_dir,
                    )

                full_answer = st.write_stream(stream)
                gen_ms = round((time.perf_counter() - t_gen_start) * 1000, 1)

                st.session_state.telemetry_logs.append(
                    {
                        "query": active_prompt,
                        "answer": full_answer,
                        "sources": sources,
                        "retrieval_ms": telemetry["retrieval_ms"],
                        "generation_ms": gen_ms,
                        "corpus_chunks": telemetry["corpus_chunks"],
                        "model_used": telemetry.get("model_used", ""),
                        "eval": None,
                    }
                )

                with st.expander("Source passages"):
                    for i, doc in enumerate(sources, 1):
                        src = doc.metadata.get("source_file", "Document")
                        pg = doc.metadata.get("page", 0) + 1
                        st.caption(f"{i}. {src} — Page {pg}")
                        st.markdown(f"> {doc.page_content}")

            active_messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                    "sources": sources,
                }
            )
            st.rerun()

# --- TAB 2: STUDY PLAN ---
with tab_plan:
    c_left, c_mid, c_right = st.columns([2.5, 1.2, 1.3])
    with c_left:
        st.markdown("#### Study Roadmap & Concept Map")
        st.caption("Structured schedule and topic dependency graph built from your syllabus.")
    with c_mid:
        days = st.selectbox(
            "Duration",
            [3, 5, 7, 14],
            index=2,
            format_func=lambda d: f"{d} Days",
            label_visibility="collapsed",
        )
    with c_right:
        if st.button("Build Roadmap", use_container_width=True, type="primary"):
            if not indexed_files:
                st.info("Index a PDF or image first.")
            else:
                with st.spinner("Mapping concepts and schedule..."):
                    st.session_state.roadmap = generate_study_roadmap(
                        selected_file=selected_file,
                        days=days,
                        db_dir=active_db_dir,
                    )
                    st.rerun()

    roadmap = st.session_state.roadmap
    if roadmap:
        plan_lines = [f"# {roadmap.get('title', 'Course Study Plan')}\n"]
        if roadmap.get("mermaid"):
            plan_lines.append(f"```mermaid\n{roadmap['mermaid']}\n```\n")
        for item in roadmap.get("schedule", []):
            plan_lines.append(f"## {item.get('day', '')} — {item.get('focus', '')}")
            for t in item.get("tasks", []):
                plan_lines.append(f"- {t}")
            plan_lines.append("")

        st.download_button(
            label="Export Study Plan (.md)",
            data="\n".join(plan_lines),
            file_name="study_roadmap.md",
            mime="text/markdown",
        )

        st.markdown(f"##### {roadmap.get('title', 'Course Study Plan')}")
        if roadmap.get("mermaid"):
            with st.expander("Topic Concept Graph", expanded=True):
                try:
                    st.mermaid(roadmap["mermaid"])
                except Exception:
                    st.code(roadmap["mermaid"], language="mermaid")

        for item in roadmap.get("schedule", []):
            tasks_md = "\n".join(f"- {t}" for t in item.get("tasks", []))
            st.markdown(
                f"""
            <div class="roadmap-card">
                <strong>{item.get('day', '')} — {item.get('focus', '')}</strong>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.markdown(tasks_md)

# --- TAB 3: FEYNMAN CHECK ---
with tab_feynman:
    st.markdown("#### Feynman Understanding Check")
    st.caption(
        "Explain a concept from your notes in plain language. The tutor grades accuracy and fills in what you missed."
    )

    f_topic = st.text_input(
        "Concept or topic name",
        placeholder="e.g., Unit 2 Core Principles or Gradient Descent",
    )
    f_attempt = st.text_area(
        "Your explanation in your own words",
        height=140,
        placeholder="Write how you would teach this topic to someone else...",
    )

    if st.button("Evaluate My Explanation", type="primary"):
        if not indexed_files:
            st.info("Index a PDF or image first.")
        elif not f_topic.strip() or not f_attempt.strip():
            st.warning("Enter both a topic name and your explanation.")
        else:
            with st.spinner("Comparing your explanation against your notes..."):
                st.session_state.feynman_result = evaluate_feynman_explanation(
                    f_topic,
                    f_attempt,
                    selected_file=selected_file,
                    db_dir=active_db_dir,
                )
                st.rerun()

    res = st.session_state.feynman_result
    if res:
        st.divider()
        st.metric("Mastery Score", f"{res.get('score', 0)} / 100")
        col_s, col_g = st.columns(2)
        with col_s:
            st.markdown("**What You Nailed**")
            for s in res.get("strengths", []):
                st.success(s)
        with col_g:
            st.markdown("**Missing or Imprecise Details**")
            for g in res.get("gaps", []):
                st.warning(g)
        st.markdown("**Refined Model Explanation**")
        st.info(res.get("refined_explanation", ""))


# --- TAB 4: SELF-ASSESSMENT ---
@st.fragment
def render_quiz_fragment():
    col_head, col_diff, col_btn = st.columns([2.4, 1.3, 1.3])
    with col_head:
        st.markdown("#### Practice Questions")
        st.caption("Generated directly from your indexed course materials.")
    with col_diff:
        difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"],
            index=1,
            label_visibility="collapsed",
        )
    with col_btn:
        if st.button("New Question Set", use_container_width=True):
            if not indexed_files:
                st.info("Index a PDF or image first.")
            else:
                with st.spinner("Drafting questions..."):
                    st.session_state.quiz_data = generate_study_deck(
                        "quiz",
                        selected_file=selected_file,
                        difficulty=difficulty,
                        db_dir=active_db_dir,
                    )
                    st.session_state.quiz_submitted = False
                    st.rerun(scope="fragment")

    if st.session_state.quiz_data:
        with st.form("quiz_form"):
            for i, item in enumerate(st.session_state.quiz_data):
                st.markdown(f"**{i+1}. {item['question']}**")
                st.radio(
                    f"Question {i+1}",
                    item["options"],
                    index=None,
                    key=f"quiz_q_{i}",
                    label_visibility="collapsed",
                )
                if i < len(st.session_state.quiz_data) - 1:
                    st.divider()

            if st.form_submit_button("Check Answers", type="primary"):
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            st.divider()
            for i, item in enumerate(st.session_state.quiz_data):
                chosen = st.session_state.get(f"quiz_q_{i}")
                if chosen == item["answer"]:
                    score += 1
                    st.success(f"**{i+1}. Correct** — {item['explanation']}")
                else:
                    st.error(
                        f"**{i+1}. Correct answer: {item['answer']}** — {item['explanation']}"
                    )
            st.metric("Score", f"{score} / {len(st.session_state.quiz_data)}")


with tab_quiz:
    render_quiz_fragment()


# --- TAB 5: FLASHCARDS ---
@st.fragment
def render_flashcards_fragment():
    col_head, col_btn = st.columns([3, 1])
    with col_head:
        st.markdown("#### Concept Cards")
        st.caption("Active recall deck built from key terms and definitions.")
    with col_btn:
        if st.button("Build Deck", use_container_width=True):
            if not indexed_files:
                st.info("Index a PDF or image first.")
            else:
                with st.spinner("Creating deck..."):
                    st.session_state.flashcards = generate_study_deck(
                        "flashcards",
                        selected_file=selected_file,
                        db_dir=active_db_dir,
                    )
                    st.session_state.card_index = 0
                    st.session_state.show_back = False
                    st.rerun(scope="fragment")

    cards = st.session_state.flashcards
    if cards:
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["Front", "Back"])
        for c in cards:
            writer.writerow([c.get("front", ""), c.get("back", "")])

        st.download_button(
            label="Export Anki Deck (.csv)",
            data=csv_buf.getvalue(),
            file_name="atelier_anki_flashcards.csv",
            mime="text/csv",
        )

        idx = st.session_state.card_index
        card = cards[idx]
        side_label = "Definition / Answer" if st.session_state.show_back else "Concept / Prompt"
        card_text = card["back"] if st.session_state.show_back else card["front"]

        st.markdown(
            f"""
        <div class="flashcard-surface">
            <div class="flashcard-tag">Card {idx + 1} of {len(cards)} &nbsp;·&nbsp; {side_label}</div>
            <div class="flashcard-body">{card_text}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Previous", disabled=(idx == 0), use_container_width=True):
                st.session_state.card_index -= 1
                st.session_state.show_back = False
                st.rerun(scope="fragment")
        with c2:
            if st.button("Flip Card", use_container_width=True, type="primary"):
                st.session_state.show_back = not st.session_state.show_back
                st.rerun(scope="fragment")
        with c3:
            if st.button("Next", disabled=(idx == len(cards) - 1), use_container_width=True):
                st.session_state.card_index += 1
                st.session_state.show_back = False
                st.rerun(scope="fragment")


with tab_cards:
    render_flashcards_fragment()

# --- TAB 6: SYSTEM TELEMETRY & RAG EVALUATION ---
with tab_eval:
    st.markdown("#### Pipeline Observability & Faithfulness Audit")
    st.caption("Live latency metrics and LLM-as-a-Judge groundedness verification.")

    logs = st.session_state.telemetry_logs
    if not logs:
        st.info(
            "Ask at least one question in the Dialogue tab to populate live retrieval and generation metrics."
        )
    else:
        avg_ret = round(sum(x["retrieval_ms"] for x in logs) / len(logs), 1)
        avg_gen = round(sum(x["generation_ms"] for x in logs) / len(logs), 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Queries Executed", len(logs))
        m2.metric("Avg Hybrid Retrieval", f"{avg_ret} ms")
        m3.metric("Avg End-to-End LLM", f"{avg_gen} ms")
        m4.metric("Indexed Chunks", total_passages)

        st.divider()
        for idx, entry in enumerate(reversed(logs)):
            real_idx = len(logs) - 1 - idx
            with st.container(border=True):
                st.markdown(f"**Query:** {entry['query']}")
                st.caption(
                    f"Model: `{entry.get('model_used', 'openai/gpt-oss-120b')}` · "
                    f"Hybrid RRF Retrieval: `{entry['retrieval_ms']} ms` · "
                    f"Total Response: `{entry['generation_ms']} ms`"
                )

                if entry["eval"] is None:
                    if st.button("Run Faithfulness Audit (LLM-as-a-Judge)", key=f"eval_btn_{real_idx}"):
                        with st.spinner("Auditing claims against retrieved passages..."):
                            st.session_state.telemetry_logs[real_idx]["eval"] = evaluate_faithfulness(
                                entry["query"],
                                entry["answer"],
                                entry["sources"],
                            )
                            st.rerun()
                else:
                    ev = entry["eval"]
                    st.success(
                        f"**Groundedness Score: {ev['faithfulness_score']}/5** · "
                        f"Unsupported Claims: **{ev['unsupported_claims']}** — {ev['verdict']}"
                    )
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


# --- MULTI-THREAD CHAT HISTORY STATE ---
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


# --- PRIVATE PER-USER SESSION DATABASE + AUTO-CLEANUP ---
if "session_db_dir" not in st.session_state:
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))

active_db_dir = st.session_state.session_db_dir
os.makedirs(active_db_dir, exist_ok=True)
cleanup_stale_sessions(base_dir=DB_DIR, max_age_hours=6.0, exclude_dir=active_db_dir)


def process_uploaded_files(files):
    with st.spinner("Running SHA-256 check, OCR (if scanned), & vectorizing..."):
        for uploaded_file in files:
            file_bytes = uploaded_file.read()
            suffix = Path(uploaded_file.name).suffix or ".pdf"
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

            if res["status"] == "duplicate":
                st.toast(f"Skipped duplicate: {uploaded_file.name}")
            elif res["status"] == "empty":
                st.warning(f"No readable text found in {uploaded_file.name}.")
            else:
                ocr_tag = " · OCR" if res.get("ocr_used") else ""
                st.toast(
                    f"Indexed {uploaded_file.name} ({res['chunks']} chunks{ocr_tag} in {res['latency_ms']} ms)"
                )
        st.session_state.uploader_key += 1
        st.rerun()


def reset_entire_library():
    next_uploader_key = st.session_state.uploader_key + 1
    for key, val in defaults.items():
        st.session_state[key] = [] if isinstance(val, list) else val
    fresh = _create_thread_dict("New Chat")
    st.session_state.chat_threads = {fresh["id"]: fresh}
    st.session_state.active_thread_id = fresh["id"]
    st.session_state.session_db_dir = os.path.join(DB_DIR, str(uuid.uuid4()))
    st.session_state.uploader_key = next_uploader_key
    st.rerun()


manifest = load_manifest(db_dir=active_db_dir)
indexed_files = {info["source_file"]: info for info in manifest.values()}
active_thread = st.session_state.chat_threads[st.session_state.active_thread_id]
active_messages = active_thread["messages"]

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### Atelier Study")
    st.caption("Hybrid RAG (BM25 + ONNX MiniLM) · Private Session")

    st.markdown('<div class="section-label">Conversations</div>', unsafe_allow_html=True)
    if st.button("+ New Chat", key="sidebar_new_chat", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    thread_ids_newest_first = list(reversed(list(st.session_state.chat_threads.keys())))
    for tid in thread_ids_newest_first:
        t_obj = st.session_state.chat_threads[tid]
        is_current = tid == st.session_state.active_thread_id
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
        "Drop PDFs or Lecture Photos",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )

    if uploaded_files and st.button("Index Selected Files", use_container_width=True, type="primary"):
        process_uploaded_files(uploaded_files)

    if indexed_files:
        pills_html = "".join(
            f'<span class="doc-pill">{name} ({info["pages"]}p{"·OCR" if info.get("ocr_used") else ""})</span>'
            for name, info in indexed_files.items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Active Scope</div>', unsafe_allow_html=True)
    scope_options = ["All Documents"] + list(indexed_files.keys())
    selected_file = st.selectbox("Filter context", scope_options, label_visibility="collapsed")

    st.markdown('<div class="section-label">Response Depth</div>', unsafe_allow_html=True)
    depth = (
        st.segmented_control(
            "Depth",
            ["Concise", "Balanced", "Deep Dive"],
            default="Balanced",
            label_visibility="collapsed",
        )
        or "Balanced"
    )

    st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
    if active_messages:
        report_lines = [
            f"# {active_thread['title']}\nExported {datetime.now().strftime('%B %d, %Y at %H:%M')}\n",
            "---\n",
        ]
        for msg in active_messages:
            role_label = "Question" if msg["role"] == "user" else "Notes"
            report_lines.append(f"### {role_label}\n{msg['content']}\n")

        st.download_button(
            label="Export Current Chat (.md)",
            data="\n".join(report_lines),
            file_name="study_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Clear Chat", use_container_width=True):
            active_thread["messages"] = []
            active_thread["title"] = "New Chat"
            st.rerun()
    with c2:
        if indexed_files and st.button("Reset Library", use_container_width=True):
            reset_entire_library()

# --- HEADER ---
total_docs = len(indexed_files)
total_passages = sum(v["chunks"] for v in indexed_files.values())

st.markdown('<div class="workspace-title">Course Notebook</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="workspace-subtitle">Scope: {selected_file} &nbsp;·&nbsp; '
    f'{total_docs} document(s) &nbsp;·&nbsp; {total_passages} indexed passages &nbsp;·&nbsp; Hybrid RRF</div>',
    unsafe_allow_html=True,
)

# --- INLINE UPLOAD BAR (PDFs + SCANNED NOTES + PHOTOS) ---
with st.expander("Upload & Manage Study PDFs / Lecture Photos", expanded=(total_docs == 0)):
    inline_files = st.file_uploader(
        "Upload PDF lecture notes, scanned pages, or whiteboard photos",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"inline_pdf_uploader_{st.session_state.uploader_key}",
    )
    u_col1, u_col2 = st.columns([3, 1])
    with u_col1:
        if inline_files and st.button(
            "Index Uploaded Files",
            key="inline_index_btn",
            use_container_width=True,
            type="primary",
        ):
            process_uploaded_files(inline_files)
    with u_col2:
        if indexed_files and st.button(
            "Reset Library",
            key="inline_reset_btn",
            use_container_width=True,
        ):
            reset_entire_library()

    if indexed_files:
        pills_html = "".join(
            f'<span class="doc-pill">{name} ({info["pages"]}p{"·OCR" if info.get("ocr_used") else ""})</span>'
            for name, info in indexed_files.items()
        )
        st.markdown(pills_html, unsafe_allow_html=True)

tab_chat, tab_plan, tab_feynman, tab_quiz, tab_cards, tab_eval = st.tabs(
    [
        "Dialogue",
        "Study Plan",
        "Feynman Check",
        "Self-Assessment",
        "Flashcards",
        "System & Eval",
    ]
)

# --- TAB 1: DIALOGUE ---
with tab_chat:
    h_col1, h_col2 = st.columns([3.2, 1.3])
    with h_col1:
        ordered_ids = list(reversed(list(st.session_state.chat_threads.keys())))
        current_idx = ordered_ids.index(st.session_state.active_thread_id)
        chosen_tid = st.selectbox(
            "Chat History",
            options=ordered_ids,
            index=current_idx,
            format_func=lambda tid: (
                f"{st.session_state.chat_threads[tid]['title']} "
                f"({len(st.session_state.chat_threads[tid]['messages']) // 2} Q&A · "
                f"{st.session_state.chat_threads[tid]['created_at']})"
            ),
            label_visibility="collapsed",
            key="dialogue_thread_selector",
        )
        if chosen_tid != st.session_state.active_thread_id:
            switch_chat_thread(chosen_tid)
            st.rerun()
    with h_col2:
        if st.button("+ New Chat", key="dialogue_new_chat_btn", use_container_width=True):
            start_new_chat()
            st.rerun()

    if indexed_files and not active_messages:
        st.markdown('<div class="section-label">Suggested Starting Points</div>', unsafe_allow_html=True)
        q_cols = st.columns(3)
        quick_prompts = [
            "Outline the core themes and structure of these notes.",
            "Extract key definitions, formulas, and rules.",
            "Break down the most complex topic step by step.",
        ]
        for idx, qp in enumerate(quick_prompts):
            if q_cols[idx].button(qp, use_container_width=True):
                st.session_state.pending_prompt = qp
                st.rerun()

    for msg in active_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("Source passages"):
                    for i, doc in enumerate(msg["sources"], 1):
                        src = doc.metadata.get("source_file", "Document")
                        pg = doc.metadata.get("page", 0) + 1
                        st.caption(f"{i}. {src} — Page {pg}")
                        st.markdown(f"> {doc.page_content}")

    user_input = st.chat_input("Ask a question or request an explanation...")
    active_prompt = st.session_state.pop("pending_prompt", None) or user_input

    if active_prompt:
        if not indexed_files:
            st.info("Upload and index a PDF or photo in the box above to begin.")
        else:
            if not active_messages:
                short_title = active_prompt.strip().replace("\n", " ")
                active_thread["title"] = (
                    (short_title[:34] + "...") if len(short_title) > 34 else short_title
                )

            active_messages.append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                t_gen_start = time.perf_counter()
                stream, sources, telemetry = stream_question(
                    active_prompt,
                    chat_history=active_messages[:-1],
                    selected_file=selected_file,
                    depth=depth,
                    db_dir=active_db_dir,
                )
                full_answer = st.write_stream(stream)
                gen_ms = round((time.perf_counter() - t_gen_start) * 1000, 1)

                st.session_state.telemetry_logs.append(
                    {
                        "query": active_prompt,
                        "answer": full_answer,
                        "sources": sources,
                        "retrieval_ms": telemetry["retrieval_ms"],
                        "generation_ms": gen_ms,
                        "corpus_chunks": telemetry["corpus_chunks"],
                        "model_used": telemetry.get("model_used", ""),
                        "eval": None,
                    }
                )

                with st.expander("Source passages"):
                    for i, doc in enumerate(sources, 1):
                        src = doc.metadata.get("source_file", "Document")
                        pg = doc.metadata.get("page", 0) + 1
                        st.caption(f"{i}. {src} — Page {pg}")
                        st.markdown(f"> {doc.page_content}")

            active_messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                    "sources": sources,
                }
            )
            st.rerun()

# --- TAB 2: STUDY PLAN ---
with tab_plan:
    c_left, c_mid, c_right = st.columns([2.5, 1.2, 1.3])
    with c_left:
        st.markdown("#### Study Roadmap & Concept Map")
        st.caption("Structured schedule and topic dependency graph built from your syllabus.")
    with c_mid:
        days = st.selectbox(
            "Duration",
            [3, 5, 7, 14],
            index=2,
            format_func=lambda d: f"{d} Days",
            label_visibility="collapsed",
        )
    with c_right:
        if st.button("Build Roadmap", use_container_width=True, type="primary"):
            if not indexed_files:
                st.info("Index a PDF first.")
            else:
                with st.spinner("Mapping concepts and schedule..."):
                    st.session_state.roadmap = generate_study_roadmap(
                        selected_file=selected_file,
                        days=days,
                        db_dir=active_db_dir,
                    )
                    st.rerun()

    roadmap = st.session_state.roadmap
    if roadmap:
        plan_lines = [f"# {roadmap.get('title', 'Course Study Plan')}\n"]
        if roadmap.get("mermaid"):
            plan_lines.append(f"```mermaid\n{roadmap['mermaid']}\n```\n")
        for item in roadmap.get("schedule", []):
            plan_lines.append(f"## {item.get('day', '')} — {item.get('focus', '')}")
            for t in item.get("tasks", []):
                plan_lines.append(f"- {t}")
            plan_lines.append("")

        st.download_button(
            label="Export Study Plan (.md)",
            data="\n".join(plan_lines),
            file_name="study_roadmap.md",
            mime="text/markdown",
        )

        st.markdown(f"##### {roadmap.get('title', 'Course Study Plan')}")
        if roadmap.get("mermaid"):
            with st.expander("Topic Concept Graph", expanded=True):
                try:
                    st.mermaid(roadmap["mermaid"])
                except Exception:
                    st.code(roadmap["mermaid"], language="mermaid")

        for item in roadmap.get("schedule", []):
            tasks_md = "\n".join(f"- {t}" for t in item.get("tasks", []))
            st.markdown(
                f"""
            <div class="roadmap-card">
                <strong>{item.get('day', '')} — {item.get('focus', '')}</strong>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.markdown(tasks_md)

# --- TAB 3: FEYNMAN CHECK ---
with tab_feynman:
    st.markdown("#### Feynman Understanding Check")
    st.caption(
        "Explain a concept from your notes in plain language. The tutor grades accuracy and fills in what you missed."
    )

    f_topic = st.text_input(
        "Concept or topic name",
        placeholder="e.g., Unit 2 Core Principles or Gradient Descent",
    )
    f_attempt = st.text_area(
        "Your explanation in your own words",
        height=140,
        placeholder="Write how you would teach this topic to someone else...",
    )

    if st.button("Evaluate My Explanation", type="primary"):
        if not indexed_files:
            st.info("Index a PDF first.")
        elif not f_topic.strip() or not f_attempt.strip():
            st.warning("Enter both a topic name and your explanation.")
        else:
            with st.spinner("Comparing your explanation against your notes..."):
                st.session_state.feynman_result = evaluate_feynman_explanation(
                    f_topic,
                    f_attempt,
                    selected_file=selected_file,
                    db_dir=active_db_dir,
                )
                st.rerun()

    res = st.session_state.feynman_result
    if res:
        st.divider()
        st.metric("Mastery Score", f"{res.get('score', 0)} / 100")
        col_s, col_g = st.columns(2)
        with col_s:
            st.markdown("**What You Nailed**")
            for s in res.get("strengths", []):
                st.success(s)
        with col_g:
            st.markdown("**Missing or Imprecise Details**")
            for g in res.get("gaps", []):
                st.warning(g)
        st.markdown("**Refined Model Explanation**")
        st.info(res.get("refined_explanation", ""))


# --- TAB 4: SELF-ASSESSMENT (ZERO-LAG FRAGMENT) ---
@st.fragment
def render_quiz_fragment():
    col_head, col_diff, col_btn = st.columns([2.4, 1.3, 1.3])
    with col_head:
        st.markdown("#### Practice Questions")
        st.caption("Generated directly from your indexed course materials.")
    with col_diff:
        difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"],
            index=1,
            label_visibility="collapsed",
        )
    with col_btn:
        if st.button("New Question Set", use_container_width=True):
            if not indexed_files:
                st.info("Index a PDF first.")
            else:
                with st.spinner("Drafting questions..."):
                    st.session_state.quiz_data = generate_study_deck(
                        "quiz",
                        selected_file=selected_file,
                        difficulty=difficulty,
                        db_dir=active_db_dir,
                    )
                    st.session_state.quiz_submitted = False
                    st.rerun(scope="fragment")

    if st.session_state.quiz_data:
        with st.form("quiz_form"):
            for i, item in enumerate(st.session_state.quiz_data):
                st.markdown(f"**{i+1}. {item['question']}**")
                st.radio(
                    f"Question {i+1}",
                    item["options"],
                    index=None,
                    key=f"quiz_q_{i}",
                    label_visibility="collapsed",
                )
                if i < len(st.session_state.quiz_data) - 1:
                    st.divider()

            if st.form_submit_button("Check Answers", type="primary"):
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            st.divider()
            for i, item in enumerate(st.session_state.quiz_data):
                chosen = st.session_state.get(f"quiz_q_{i}")
                if chosen == item["answer"]:
                    score += 1
                    st.success(f"**{i+1}. Correct** — {item['explanation']}")
                else:
                    st.error(
                        f"**{i+1}. Correct answer: {item['answer']}** — {item['explanation']}"
                    )
            st.metric("Score", f"{score} / {len(st.session_state.quiz_data)}")


with tab_quiz:
    render_quiz_fragment()


# --- TAB 5: FLASHCARDS (ZERO-LAG FRAGMENT + ANKI CSV EXPORT) ---
@st.fragment
def render_flashcards_fragment():
    col_head, col_btn = st.columns([3, 1])
    with col_head:
        st.markdown("#### Concept Cards")
        st.caption("Active recall deck built from key terms and definitions.")
    with col_btn:
        if st.button("Build Deck", use_container_width=True):
            if not indexed_files:
                st.info("Index a PDF first.")
            else:
                with st.spinner("Creating deck..."):
                    st.session_state.flashcards = generate_study_deck(
                        "flashcards",
                        selected_file=selected_file,
                        db_dir=active_db_dir,
                    )
                    st.session_state.card_index = 0
                    st.session_state.show_back = False
                    st.rerun(scope="fragment")

    cards = st.session_state.flashcards
    if cards:
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["Front", "Back"])
        for c in cards:
            writer.writerow([c.get("front", ""), c.get("back", "")])

        st.download_button(
            label="Export Anki Deck (.csv)",
            data=csv_buf.getvalue(),
            file_name="atelier_anki_flashcards.csv",
            mime="text/csv",
        )

        idx = st.session_state.card_index
        card = cards[idx]
        side_label = "Definition / Answer" if st.session_state.show_back else "Concept / Prompt"
        card_text = card["back"] if st.session_state.show_back else card["front"]

        st.markdown(
            f"""
        <div class="flashcard-surface">
            <div class="flashcard-tag">Card {idx + 1} of {len(cards)} &nbsp;·&nbsp; {side_label}</div>
            <div class="flashcard-body">{card_text}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Previous", disabled=(idx == 0), use_container_width=True):
                st.session_state.card_index -= 1
                st.session_state.show_back = False
                st.rerun(scope="fragment")
        with c2:
            if st.button("Flip Card", use_container_width=True, type="primary"):
                st.session_state.show_back = not st.session_state.show_back
                st.rerun(scope="fragment")
        with c3:
            if st.button("Next", disabled=(idx == len(cards) - 1), use_container_width=True):
                st.session_state.card_index += 1
                st.session_state.show_back = False
                st.rerun(scope="fragment")


with tab_cards:
    render_flashcards_fragment()

# --- TAB 6: SYSTEM TELEMETRY & RAG EVALUATION ---
with tab_eval:
    st.markdown("#### Pipeline Observability & Faithfulness Audit")
    st.caption("Live latency metrics and LLM-as-a-Judge groundedness verification.")

    logs = st.session_state.telemetry_logs
    if not logs:
        st.info(
            "Ask at least one question in the Dialogue tab to populate live retrieval and generation metrics."
        )
    else:
        avg_ret = round(sum(x["retrieval_ms"] for x in logs) / len(logs), 1)
        avg_gen = round(sum(x["generation_ms"] for x in logs) / len(logs), 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Queries Executed", len(logs))
        m2.metric("Avg Hybrid Retrieval", f"{avg_ret} ms")
        m3.metric("Avg End-to-End LLM", f"{avg_gen} ms")
        m4.metric("Indexed Chunks", total_passages)

        st.divider()
        for idx, entry in enumerate(reversed(logs)):
            real_idx = len(logs) - 1 - idx
            with st.container(border=True):
                st.markdown(f"**Query:** {entry['query']}")
                st.caption(
                    f"Model: `{entry.get('model_used', 'openai/gpt-oss-120b')}` · "
                    f"Hybrid RRF Retrieval: `{entry['retrieval_ms']} ms` · "
                    f"Total Response: `{entry['generation_ms']} ms`"
                )

                if entry["eval"] is None:
                    if st.button("Run Faithfulness Audit (LLM-as-a-Judge)", key=f"eval_btn_{real_idx}"):
                        with st.spinner("Auditing claims against retrieved passages..."):
                            st.session_state.telemetry_logs[real_idx]["eval"] = evaluate_faithfulness(
                                entry["query"],
                                entry["answer"],
                                entry["sources"],
                            )
                            st.rerun()
                else:
                    ev = entry["eval"]
                    st.success(
                        f"**Groundedness Score: {ev['faithfulness_score']}/5** · "
                        f"Unsupported Claims: **{ev['unsupported_claims']}** — {ev['verdict']}"
                    )
