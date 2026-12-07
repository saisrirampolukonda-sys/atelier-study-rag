import os
import re
import json
import time
import base64
import shutil
import hashlib
import threading
import urllib.request
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from rank_bm25 import BM25Okapi

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

DB_DIR = "./chroma_study_db"
REASONING_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "openai/gpt-oss-20b"

VISION_MODEL_CANDIDATES = [
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.2-90b-vision-preview",
    "llama-3.2-11b-vision-preview",
]
_RESOLVED_VISION_MODEL = None
_VISION_LOCK = threading.Lock()

_CACHED_ONNX_EF = None
_ONNX_LOCK = threading.Lock()


class LocalMiniLMEmbeddings(Embeddings):
    """Thread-safe shared 384-dim ONNX MiniLM-L6-v2 embeddings across concurrent sessions."""

    def __init__(self):
        global _CACHED_ONNX_EF
        if _CACHED_ONNX_EF is None:
            with _ONNX_LOCK:
                if _CACHED_ONNX_EF is None:
                    _CACHED_ONNX_EF = ONNXMiniLM_L6_V2()
        self.ef = _CACHED_ONNX_EF

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vec)) for vec in self.ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self.ef([text])[0]))


def get_embeddings():
    return LocalMiniLMEmbeddings()


def get_llm(temperature: float = 0.2, fast: bool = False, json_mode: bool = False):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets or .env!")
    llm = ChatGroq(
        model=FAST_MODEL if fast else REASONING_MODEL,
        temperature=temperature,
        api_key=api_key,
        max_retries=3,
    )
    if json_mode:
        return llm.bind(response_format={"type": "json_object"})
    return llm


def resolve_active_vision_model(api_key: str) -> str:
    """Queries Groq's live /models endpoint for this API key and selects an active vision model."""
    global _RESOLVED_VISION_MODEL
    if _RESOLVED_VISION_MODEL:
        return _RESOLVED_VISION_MODEL

    with _VISION_LOCK:
        if _RESOLVED_VISION_MODEL:
            return _RESOLVED_VISION_MODEL

        try:
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/models",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "atelier-study",
                },
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            available_ids = [
                m["id"] for m in payload.get("data", []) if m.get("active", True)
            ]

            for candidate in VISION_MODEL_CANDIDATES:
                if candidate in available_ids:
                    _RESOLVED_VISION_MODEL = candidate
                    return candidate

            for mid in available_ids:
                low = mid.lower()
                if any(k in low for k in ("llama-4", "vision", "multimodal", "vl")):
                    _RESOLVED_VISION_MODEL = mid
                    return mid
        except Exception:
            pass

    return VISION_MODEL_CANDIDATES[0]


def get_vision_llm(model_id: str | None = None):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets or .env!")
    chosen = model_id or resolve_active_vision_model(api_key)
    return ChatGroq(
        model=chosen,
        temperature=0.15,
        api_key=api_key,
        max_retries=2,
    )


def analyze_image_bytes(
    image_bytes: bytes, mime_type: str = "image/png", context_hint: str = ""
) -> str:
    """Uses Groq Vision to deeply explain objects, diagrams, charts, equations, and scenes."""
    global _RESOLVED_VISION_MODEL
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets or .env!")

    b64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt_text = (
        "You are an expert visual tutor examining an uploaded picture (diagram, chart, schematic, slide, "
        "equation, handwritten note, or real-world scene). Describe what is actually in the picture—not just text:\n"
        "1. **What Is in This Picture:** Identify the main subject, scene, diagram type, or objects shown.\n"
        "2. **Visual Details, Structure & Flow:** Describe shapes, components, arrows, axes, trends, spatial layout, and how parts interact.\n"
        "3. **Visible Labels, Text & Equations:** Transcribe any labels, formulas, or annotations accurately using $...$ for inline LaTeX and $$...$$ for block equations.\n"
        "4. **Concept Explanation & Key Takeaways:** Explain what the image teaches or demonstrates."
    )
    if context_hint:
        prompt_text += f"\nContext hint: {context_hint}"

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
        ]
    )

    primary = resolve_active_vision_model(api_key)
    candidates = [primary] + [m for m in VISION_MODEL_CANDIDATES if m != primary]
    last_err = None

    for model_id in candidates:
        try:
            response = get_vision_llm(model_id=model_id).invoke([message])
            _RESOLVED_VISION_MODEL = model_id
            return response.content.strip()
        except Exception as exc:
            last_err = exc
            err_str = str(exc).lower()
            if any(
                token in err_str
                for token in ("not_found", "404", "decommissioned", "does not exist")
            ):
                continue
            raise

    raise RuntimeError(
        f"No active Groq Vision model succeeded for your API key. Last error: {last_err}"
    )


def cleanup_stale_sessions(
    base_dir: str = DB_DIR, max_age_hours: float = 6.0, exclude_dir: str | None = None
):
    """Deletes abandoned session folders older than max_age_hours to keep cloud storage clean."""
    base_path = Path(base_dir)
    if not base_path.exists():
        return
    cutoff = time.time() - (max_age_hours * 3600)
    exclude_resolved = Path(exclude_dir).resolve() if exclude_dir else None

    for child in base_path.iterdir():
        if not child.is_dir():
            continue
        if exclude_resolved and child.resolve() == exclude_resolved:
            continue
        try:
            if child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except Exception:
            pass


def _compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def _manifest_path(db_dir: str) -> Path:
    return Path(db_dir) / "manifest.json"


def load_manifest(db_dir: str = DB_DIR) -> dict:
    path = _manifest_path(db_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_manifest(manifest: dict, db_dir: str = DB_DIR):
    Path(db_dir).mkdir(parents=True, exist_ok=True)
    _manifest_path(db_dir).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _safe_parse_json(raw: str):
    """Resiliently parses JSON from LLM output even if wrapped in markdown or prose."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def _tokenize_for_bm25(text: str) -> list[str]:
    """Strips punctuation so technical terms and symbols match cleanly."""
    return re.findall(r"\w+", text.lower())


def _extract_vision_for_pages(
    pdf_path: str, page_indices: list[int], source_name: str, file_hash: str
) -> dict[int, Document]:
    """Renders specific image-only/diagram PDF pages and analyzes them with Groq Vision."""
    import fitz

    vision_docs: dict[int, Document] = {}
    if not page_indices:
        return vision_docs

    pdf_doc = fitz.open(pdf_path)
    try:
        for page_idx in page_indices[:12]:
            if page_idx >= len(pdf_doc):
                continue
            page = pdf_doc[page_idx]
            pix = page.get_pixmap(dpi=130)
            img_bytes = pix.tobytes("png")
            analysis = analyze_image_bytes(
                img_bytes,
                mime_type="image/png",
                context_hint=f"Page {page_idx + 1} of document '{source_name}'",
            )
            vision_docs[page_idx] = Document(
                page_content=analysis,
                metadata={
                    "source_file": source_name,
                    "file_hash": file_hash,
                    "page": page_idx,
                    "vision": True,
                },
            )
    finally:
        pdf_doc.close()
    return vision_docs


def ingest_study_file(
    file_path: str,
    file_bytes: bytes,
    source_name: str = "notes.pdf",
    db_dir: str = DB_DIR,
) -> dict:
    """Ingests PDFs (with per-page Vision fallback for diagram/scanned slides) or images."""
    t0 = time.perf_counter()
    file_hash = _compute_file_hash(file_bytes)
    manifest = load_manifest(db_dir=db_dir)

    if file_hash in manifest:
        return {
            "status": "duplicate",
            "pages": manifest[file_hash]["pages"],
            "chunks": manifest[file_hash]["chunks"],
            "latency_ms": 0,
            "vision_used": manifest[file_hash].get("vision_used", False),
            "vision_summary": manifest[file_hash].get("vision_summary", ""),
        }

    ext = Path(source_name).suffix.lower()
    vision_used = False
    vision_summary = ""

    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        vision_summary = analyze_image_bytes(
            file_bytes,
            mime_type=mime_map.get(ext, "image/png"),
            context_hint=f"Uploaded image file '{source_name}'",
        )
        docs = [
            Document(
                page_content=vision_summary,
                metadata={
                    "source_file": source_name,
                    "file_hash": file_hash,
                    "page": 0,
                    "vision": True,
                },
            )
        ]
        vision_used = True
    else:
        loader = PyPDFLoader(file_path)
        raw_docs = loader.load()

        # Identify individual pages with almost no extractable text (diagrams, scans, equations)
        low_text_indices = [
            idx
            for idx, doc in enumerate(raw_docs)
            if len(doc.page_content.strip()) < 30
        ]

        vision_page_map = _extract_vision_for_pages(
            file_path, low_text_indices, source_name, file_hash
        )
        if vision_page_map:
            vision_used = True
            first_v_idx = sorted(vision_page_map.keys())[0]
            vision_summary = vision_page_map[first_v_idx].page_content

        docs = []
        for idx, doc in enumerate(raw_docs):
            if idx in vision_page_map:
                docs.append(vision_page_map[idx])
            else:
                doc.metadata["source_file"] = source_name
                doc.metadata["file_hash"] = file_hash
                docs.append(doc)

    non_empty_docs = [d for d in docs if d.page_content.strip()]
    if not non_empty_docs:
        return {
            "status": "empty",
            "pages": len(docs),
            "chunks": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "vision_used": vision_used,
            "vision_summary": "",
        }

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(non_empty_docs)

    Path(db_dir).mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_dir,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    manifest[file_hash] = {
        "source_file": source_name,
        "pages": len(docs),
        "chunks": len(chunks),
        "latency_ms": latency_ms,
        "vision_used": vision_used,
        "vision_summary": vision_summary,
    }
    save_manifest(manifest, db_dir=db_dir)

    return {
        "status": "indexed",
        "pages": len(docs),
        "chunks": len(chunks),
        "latency_ms": latency_ms,
        "vision_used": vision_used,
        "vision_summary": vision_summary,
    }


def _build_where_filter(selected_file: str, db_dir: str) -> dict | None:
    if selected_file and selected_file != "All Documents":
        return {"source_file": selected_file}
    active_files = list(
        {info["source_file"] for info in load_manifest(db_dir=db_dir).values()}
    )
    if len(active_files) == 1:
        return {"source_file": active_files[0]}
    if len(active_files) > 1:
        return {"source_file": {"$in": active_files}}
    return None


def retrieve_broad_coverage(
    selected_file: str = "All Documents",
    target_chunks: int = 12,
    db_dir: str = DB_DIR,
) -> list[Document]:
    """Samples chunks evenly across all pages so middle/late proofs aren't skipped."""
    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=get_embeddings(),
    )
    where_filter = _build_where_filter(selected_file, db_dir)
    raw = vectorstore.get(where=where_filter)
    texts = raw.get("documents", [])
    metas = raw.get("metadatas", [])
    if not texts:
        return []

    docs = [Document(page_content=t, metadata=m) for t, m in zip(texts, metas)]
    docs.sort(
        key=lambda d: (d.metadata.get("source_file", ""), d.metadata.get("page", 0))
    )

    if len(docs) <= target_chunks:
        return docs

    step = len(docs) / target_chunks
    return [docs[int(i * step)] for i in range(target_chunks)]


def hybrid_retrieve(
    query: str,
    k: int = 6,
    selected_file: str = "All Documents",
    db_dir: str = DB_DIR,
) -> tuple[list, dict]:
    """
    Combines Dense Vector Search (MMR) + Sparse Lexical Search (BM25)
    using Reciprocal Rank Fusion (RRF), strictly scoped to the caller's session db_dir.
    """
    t0 = time.perf_counter()
    vectorstore = Chroma(
        persist_directory=db_dir,
        embedding_function=get_embeddings(),
    )

    search_kwargs = {"k": k * 2}
    where_filter = _build_where_filter(selected_file, db_dir)
    if where_filter:
        search_kwargs["filter"] = where_filter

    dense_docs = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    ).invoke(query)

    raw_collection = vectorstore.get(where=where_filter)
    all_texts = raw_collection.get("documents", [])
    all_metas = raw_collection.get("metadatas", [])

    rrf_scores = {}
    doc_lookup = {}
    rrf_k = 60

    for rank, doc in enumerate(dense_docs):
        key = (
            doc.metadata.get("source_file"),
            doc.metadata.get("page"),
            doc.page_content[:80],
        )
        doc_lookup[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    if all_texts:
        tokenized_corpus = [_tokenize_for_bm25(t) for t in all_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(_tokenize_for_bm25(query))
        top_bm25_idx = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[: k * 2]

        for rank, idx in enumerate(top_bm25_idx):
            if scores[idx] <= 0:
                continue
            meta = all_metas[idx] if all_metas else {}
            content = all_texts[idx]
            key = (meta.get("source_file"), meta.get("page"), content[:80])
            if key not in doc_lookup:
                doc_lookup[key] = Document(page_content=content, metadata=meta)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[
        :k
    ]
    fused_docs = [doc_lookup[key] for key in ranked_keys]

    retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
    telemetry = {
        "retrieval_ms": retrieval_ms,
        "dense_candidates": len(dense_docs),
        "corpus_chunks": len(all_texts),
        "fused_returned": len(fused_docs),
    }
    return fused_docs, telemetry


def _format_context(docs) -> str:
    return "\n\n".join(
        f"[{doc.metadata.get('source_file', 'Document')}, Page {doc.metadata.get('page', 0) + 1}]: {doc.page_content}"
        for doc in docs
    )


def _is_broad_summary_query(question: str) -> bool:
    q = question.lower()
    broad_keywords = (
        "summarize",
        "summary",
        "overview",
        "walkthrough",
        "walk-through",
        "explain the whole",
        "explain everything",
        "entire pdf",
        "all topics",
        "main concepts",
        "study guide",
        "exam prep",
    )
    return any(kw in q for kw in broad_keywords)


def stream_question(
    question: str,
    chat_history: list[dict] | None = None,
    selected_file: str = "All Documents",
    depth: str = "Balanced",
    db_dir: str = DB_DIR,
):
    """Streams a grounded tutor response with full-document coverage for broad queries."""
    search_query = question
    if chat_history:
        recent_user_msgs = [
            m["content"] for m in chat_history if m["role"] == "user"
        ][-1:]
        if recent_user_msgs:
            search_query = f"{recent_user_msgs[0]} {question}"

    retrieved_docs, telemetry = hybrid_retrieve(
        search_query,
        k=6,
        selected_file=selected_file,
        db_dir=db_dir,
    )

    # Blend in evenly-sampled chunks across the entire document for broad summary/prep queries
    if _is_broad_summary_query(question):
        broad_docs = retrieve_broad_coverage(
            selected_file=selected_file,
            target_chunks=10,
            db_dir=db_dir,
        )
        seen = {
            (d.metadata.get("source_file"), d.metadata.get("page"), d.page_content[:80])
            for d in retrieved_docs
        }
        for bdoc in broad_docs:
            key = (
                bdoc.metadata.get("source_file"),
                bdoc.metadata.get("page"),
                bdoc.page_content[:80],
            )
            if key not in seen:
                retrieved_docs.append(bdoc)
                seen.add(key)
        retrieved_docs.sort(
            key=lambda d: (
                d.metadata.get("source_file", ""),
                d.metadata.get("page", 0),
            )
        )
        telemetry["fused_returned"] = len(retrieved_docs)

    history_text = "None"
    if chat_history:
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
        )

    style_rules = {
        "Concise": "Keep the answer brief, scannable, and bullet-pointed (under 150 words).",
        "Balanced": "Explain concepts as a smooth, flowing narrative using clear paragraphs and short bullet lists. Do NOT use Markdown tables unless the student explicitly asks to compare items side-by-side.",
        "Deep Dive": "Provide an exhaustive, textbook-style narrative walkthrough with step-by-step mathematical derivations, intuition, and edge cases. Avoid Markdown tables unless explicitly requested.",
    }.get(depth, "Give a clear, narrative explanation.")

    use_fast_model = depth == "Concise"
    telemetry["model_used"] = FAST_MODEL if use_fast_model else REASONING_MODEL

    prompt = ChatPromptTemplate.from_template(
        """
    You are an expert AI Study Assistant and tutor. Answer strictly using the provided Course Context.
- Style requirement: {style}
- Always cite the exact document name and page number (e.g., [Document.pdf, Page 1]).
- Format all inline math with single dollar signs ($x^2$) and block equations with double dollar signs ($$\\sum_{{t=1}}^T \\alpha_t$$). Never wrap LaTeX expressions in plain parentheses like (x^2).
- If the student asks for external study resources (like YouTube videos or tutorials), state clearly that external links are not in the PDF, then provide 3-5 exact YouTube search queries based on the key concepts in the Course Context.
- If a factual question is not covered in the uploaded materials, state that clearly without guessing.

    Recent Conversation:
    {history}

    Course Context:
    {context}

    Student Question: {question}
    """
    )

    chain = prompt | get_llm(temperature=0.2, fast=use_fast_model) | StrOutputParser()
    stream = chain.stream(
        {
            "style": style_rules,
            "history": history_text,
            "context": _format_context(retrieved_docs),
            "question": question,
        }
    )
    return stream, retrieved_docs, telemetry


def stream_visual_question(
    question: str,
    image_items: list[dict],
    chat_history: list[dict] | None = None,
    selected_file: str = "All Documents",
    depth: str = "Balanced",
    db_dir: str = DB_DIR,
):
    """Streams an answer by directly inspecting the actual image pixels via Groq Vision + RAG context."""
    api_key = os.getenv("GROQ_API_KEY") or ""
    active_vmodel = resolve_active_vision_model(api_key)

    retrieved_docs, telemetry = hybrid_retrieve(
        question,
        k=4,
        selected_file=selected_file,
        db_dir=db_dir,
    )
    telemetry["model_used"] = active_vmodel

    history_text = "None"
    if chat_history:
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
        )

    style_rules = {
        "Concise": "Keep the answer brief, scannable, and bullet-pointed (under 150 words).",
        "Balanced": "Give a clear, narrative visual explanation describing objects, layout, labels, equations, and meaning. Avoid Markdown tables unless explicitly requested.",
        "Deep Dive": "Provide an exhaustive visual and conceptual narrative breakdown of every element, relationship, and implication shown in the image.",
    }.get(depth, "Give a clear, detailed visual explanation.")

    text_prompt = (
        f"You are an expert visual tutor looking directly at the student's uploaded study picture(s).\n"
        f"- Describe and explain what is actually visually present in the picture (objects, diagrams, graphs, arrows, colors, layout, equations, and meaning)—never limit yourself to just reading words.\n"
        f"- Format all inline math with single dollar signs ($x^2$) and block equations with double dollar signs ($$E = mc^2$$).\n"
        f"- Style requirement: {style_rules}\n"
        f"- Cite the image filename (e.g., [diagram.png]).\n\n"
        f"Recent Conversation:\n{history_text}\n\n"
        f"Indexed Notes Context:\n{_format_context(retrieved_docs)}\n\n"
        f"Student Question: {question}"
    )

    content_blocks = [{"type": "text", "text": text_prompt}]
    for item in image_items[:3]:
        b64 = base64.b64encode(item["bytes"]).decode("utf-8")
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{item['mime']};base64,{b64}"},
            }
        )

    vision_llm = get_vision_llm(model_id=active_vmodel)
    stream = (vision_llm | StrOutputParser()).stream(
        [HumanMessage(content=content_blocks)]
    )
    return stream, retrieved_docs, telemetry


def evaluate_faithfulness(question: str, answer: str, docs: list) -> dict:
    """LLM-as-a-Judge evaluator scoring groundedness (1-5) and citation accuracy."""
    prompt = ChatPromptTemplate.from_template(
        """
    Evaluate whether the Answer is strictly supported by the Context without hallucination.
    Return ONLY valid JSON with keys:
    "faithfulness_score" (integer 1 to 5, where 5 = 100% grounded in context),
    "unsupported_claims" (integer count of claims not found in context),
    "verdict" (short 1-sentence justification).

    Question: {question}
    Context: {context}
    Answer: {answer}
    """
    )
    chain = (
        prompt
        | get_llm(temperature=0.0, fast=False, json_mode=True)
        | StrOutputParser()
    )
    raw = chain.invoke(
        {
            "question": question,
            "context": _format_context(docs),
            "answer": answer,
        }
    )
    return _safe_parse_json(raw)


def generate_study_deck(
    mode: str = "quiz",
    selected_file: str = "All Documents",
    difficulty: str = "Medium",
    db_dir: str = DB_DIR,
) -> list[dict]:
    docs = retrieve_broad_coverage(
        selected_file=selected_file,
        target_chunks=12,
        db_dir=db_dir,
    )

    if mode == "quiz":
        instruction = f"""
        Create 5 {difficulty}-difficulty multiple-choice practice questions spanning the entire Course Context (early, middle, and late pages).
        Return ONLY valid JSON as an object with a single key "items" containing a list of 5 objects, each with keys:
        "question" (string),
        "options" (list of 4 strings),
        "answer" (exact string matching one of the 4 options),
        "explanation" (string with citation, e.g., [File.pdf, Page 2]).
        """
    else:
        instruction = """
        Create 8 study flashcards covering key terms, formulas, and proofs spanning the entire Course Context.
        Return ONLY valid JSON as an object with a single key "items" containing a list of 8 objects, each with keys:
        "front" (term or question string),
        "back" (clear definition or answer with citation, e.g., [File.pdf, Page 1]).
        """

    prompt = ChatPromptTemplate.from_template(
        "{instruction}\n\nCourse Context:\n{context}"
    )
    chain = (
        prompt
        | get_llm(temperature=0.1, fast=True, json_mode=True)
        | StrOutputParser()
    )
    raw = chain.invoke(
        {"instruction": instruction, "context": _format_context(docs)}
    )
    parsed = _safe_parse_json(raw)
    if isinstance(parsed, dict) and "items" in parsed:
        return parsed["items"]
    return parsed


def generate_study_roadmap(
    selected_file: str = "All Documents",
    days: int = 7,
    db_dir: str = DB_DIR,
) -> dict:
    docs = retrieve_broad_coverage(
        selected_file=selected_file,
        target_chunks=12,
        db_dir=db_dir,
    )

    instruction = f"""
    Build a {days}-day structured study plan and a clean Mermaid flowchart (`graph TD`) showing how all topics across the Course Context connect.
    Return ONLY valid JSON with keys:
    "title" (string),
    "mermaid" (valid Mermaid flowchart code starting with `graph TD`, using simple alphanumeric node IDs like A[Topic 1] --> B[Topic 2]),
    "schedule" (list of objects, each with "day" (string), "focus" (string), "tasks" (list of 2-3 actionable tasks with citations)).
    """

    prompt = ChatPromptTemplate.from_template(
        "{instruction}\n\nCourse Context:\n{context}"
    )
    chain = (
        prompt
        | get_llm(temperature=0.15, fast=False, json_mode=True)
        | StrOutputParser()
    )
    raw = chain.invoke(
        {"instruction": instruction, "context": _format_context(docs)}
    )
    return _safe_parse_json(raw)


def evaluate_feynman_explanation(
    topic: str,
    student_explanation: str,
    selected_file: str = "All Documents",
    db_dir: str = DB_DIR,
) -> dict:
    docs, _ = hybrid_retrieve(
        topic,
        k=6,
        selected_file=selected_file,
        db_dir=db_dir,
    )

    instruction = """
    Grade a student's Feynman-technique explanation of a topic against the Course Context.
    Return ONLY valid JSON with keys:
    "score" (integer 0 to 100),
    "strengths" (list of strings of what the student got right),
    "gaps" (list of strings of missing details or inaccuracies, with citations),
    "refined_explanation" (a clear, jargon-free 3-4 sentence model explanation grounded in the context with citations).
    """

    prompt = ChatPromptTemplate.from_template(
        "{instruction}\n\nTopic: {topic}\nStudent's Explanation: {student_text}\n\nCourse Context:\n{context}"
    )
    chain = (
        prompt
        | get_llm(temperature=0.1, fast=False, json_mode=True)
        | StrOutputParser()
    )
    raw = chain.invoke(
        {
            "instruction": instruction,
            "topic": topic,
            "student_text": student_explanation,
            "context": _format_context(docs),
        }
    )
    return _safe_parse_json(raw)
