import os
import json
import time
import shutil
import hashlib
import threading
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from rank_bm25 import BM25Okapi

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

DB_DIR = "./chroma_study_db"
REASONING_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "openai/gpt-oss-20b"

_CACHED_ONNX_EF = None
_ONNX_LOCK = threading.Lock()
_CACHED_OCR = None
_OCR_LOCK = threading.Lock()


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


def _get_ocr_engine():
    global _CACHED_OCR
    if _CACHED_OCR is None:
        with _OCR_LOCK:
            if _CACHED_OCR is None:
                from rapidocr_onnxruntime import RapidOCR
                _CACHED_OCR = RapidOCR()
    return _CACHED_OCR


def get_llm(temperature: float = 0.2, fast: bool = False):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets or .env!")
    return ChatGroq(
        model=FAST_MODEL if fast else REASONING_MODEL,
        temperature=temperature,
        api_key=api_key,
        max_retries=3,
    )


def cleanup_stale_sessions(base_dir: str = DB_DIR, max_age_hours: float = 6.0, exclude_dir: str | None = None):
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


def _extract_ocr_from_pdf(pdf_path: str, source_name: str, file_hash: str) -> list[Document]:
    """Fallback OCR extraction for scanned/image-only PDF pages."""
    import fitz

    ocr = _get_ocr_engine()
    docs = []
    pdf_doc = fitz.open(pdf_path)
    try:
        for page_idx in range(len(pdf_doc)):
            page = pdf_doc[page_idx]
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            result, _ = ocr(img_bytes)
            text = "\n".join(line[1] for line in result) if result else ""
            docs.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        "source_file": source_name,
                        "file_hash": file_hash,
                        "page": page_idx,
                        "ocr": True,
                    },
                )
            )
    finally:
        pdf_doc.close()
    return docs


def ingest_study_file(
    file_path: str,
    file_bytes: bytes,
    source_name: str = "notes.pdf",
    db_dir: str = DB_DIR,
) -> dict:
    """Ingests PDFs (with automatic OCR fallback for scanned pages) or lecture images (.png/.jpg)."""
    t0 = time.perf_counter()
    file_hash = _compute_file_hash(file_bytes)
    manifest = load_manifest(db_dir=db_dir)

    if file_hash in manifest:
        return {
            "status": "duplicate",
            "pages": manifest[file_hash]["pages"],
            "chunks": manifest[file_hash]["chunks"],
            "latency_ms": 0,
            "ocr_used": manifest[file_hash].get("ocr_used", False),
        }

    ext = Path(source_name).suffix.lower()
    ocr_used = False

    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        ocr = _get_ocr_engine()
        result, _ = ocr(file_bytes)
        text = "\n".join(line[1] for line in result) if result else ""
        docs = [
            Document(
                page_content=text.strip(),
                metadata={
                    "source_file": source_name,
                    "file_hash": file_hash,
                    "page": 0,
                    "ocr": True,
                },
            )
        ]
        ocr_used = True
    else:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        total_chars = sum(len(d.page_content.strip()) for d in docs)

        # If scanned PDF has virtually no selectable text, run OCR fallback
        if total_chars < 40:
            docs = _extract_ocr_from_pdf(file_path, source_name, file_hash)
            ocr_used = True
        else:
            for doc in docs:
                doc.metadata["source_file"] = source_name
                doc.metadata["file_hash"] = file_hash

    non_empty_docs = [d for d in docs if d.page_content.strip()]
    if not non_empty_docs:
        return {
            "status": "empty",
            "pages": len(docs),
            "chunks": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "ocr_used": ocr_used,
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
        "ocr_used": ocr_used,
    }
    save_manifest(manifest, db_dir=db_dir)

    return {
        "status": "indexed",
        "pages": len(docs),
        "chunks": len(chunks),
        "latency_ms": latency_ms,
        "ocr_used": ocr_used,
    }


def hybrid_retrieve(
    query: str,
    k: int = 5,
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
    where_filter = None

    if selected_file and selected_file != "All Documents":
        where_filter = {"source_file": selected_file}
    else:
        active_files = list({info["source_file"] for info in load_manifest(db_dir=db_dir).values()})
        if len(active_files) == 1:
            where_filter = {"source_file": active_files[0]}
        elif len(active_files) > 1:
            where_filter = {"source_file": {"$in": active_files}}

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
        key = (doc.metadata.get("source_file"), doc.metadata.get("page"), doc.page_content[:80])
        doc_lookup[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    if all_texts:
        tokenized_corpus = [t.lower().split() for t in all_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.lower().split())
        top_bm25_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: k * 2]

        for rank, idx in enumerate(top_bm25_idx):
            if scores[idx] <= 0:
                continue
            meta = all_metas[idx] if all_metas else {}
            content = all_texts[idx]
            key = (meta.get("source_file"), meta.get("page"), content[:80])
            if key not in doc_lookup:
                doc_lookup[key] = Document(page_content=content, metadata=meta)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:k]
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


def stream_question(
    question: str,
    chat_history: list[dict] | None = None,
    selected_file: str = "All Documents",
    depth: str = "Balanced",
    db_dir: str = DB_DIR,
):
    """Streams a grounded tutor response and routes Concise mode to fast gpt-oss-20b."""
    search_query = question
    if chat_history:
        recent_user_msgs = [m["content"] for m in chat_history if m["role"] == "user"][-1:]
        if recent_user_msgs:
            search_query = f"{recent_user_msgs[0]} {question}"

    retrieved_docs, telemetry = hybrid_retrieve(
        search_query,
        k=5,
        selected_file=selected_file,
        db_dir=db_dir,
    )

    history_text = "None"
    if chat_history:
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
        )

    style_rules = {
        "Concise": "Keep the answer brief, scannable, and bullet-pointed (under 150 words).",
        "Balanced": "Give a clear, well-structured explanation with examples and key takeaways.",
        "Deep Dive": "Provide an exhaustive, academic-level breakdown with step-by-step reasoning, edge cases, and comparisons.",
    }.get(depth, "Give a clear, well-structured explanation.")

    use_fast_model = depth == "Concise"
    telemetry["model_used"] = FAST_MODEL if use_fast_model else REASONING_MODEL

    prompt = ChatPromptTemplate.from_template(
        """
    You are an expert AI Study Assistant and tutor. Answer strictly using the provided Course Context.
- Style requirement: {style}
- Always cite the exact document name and page number (e.g., [Document.pdf, Page 1]).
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


def evaluate_faithfulness(question: str, answer: str, docs: list) -> dict:
    """LLM-as-a-Judge evaluator scoring groundedness (1-5) and citation accuracy."""
    prompt = ChatPromptTemplate.from_template(
        """
    Evaluate whether the Answer is strictly supported by the Context without hallucination.
    Return ONLY valid JSON (no markdown fences) with keys:
    "faithfulness_score" (integer 1 to 5, where 5 = 100% grounded in context),
    "unsupported_claims" (integer count of claims not found in context),
    "verdict" (short 1-sentence justification).

    Question: {question}
    Context: {context}
    Answer: {answer}
    """
    )
    chain = prompt | get_llm(temperature=0.0, fast=False) | StrOutputParser()
    raw = chain.invoke(
        {
            "question": question,
            "context": _format_context(docs),
            "answer": answer,
        }
    ).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


def generate_study_deck(
    mode: str = "quiz",
    selected_file: str = "All Documents",
    difficulty: str = "Medium",
    db_dir: str = DB_DIR,
) -> list[dict]:
    docs, _ = hybrid_retrieve(
        "main concepts, definitions, key topics, formulas, and learning objectives",
        k=7,
        selected_file=selected_file,
        db_dir=db_dir,
    )

    if mode == "quiz":
        instruction = f"""
        Create 5 {difficulty}-difficulty multiple-choice practice questions strictly from the Course Context.
        Return ONLY valid JSON (no markdown fences) as a list of objects with keys:
        "question" (string),
        "options" (list of 4 strings),
        "answer" (exact string matching one of the 4 options),
        "explanation" (string with citation, e.g., [File.pdf, Page 2]).
        """
    else:
        instruction = """
        Create 8 study flashcards covering key terms, formulas, or concepts strictly from the Course Context.
        Return ONLY valid JSON (no markdown fences) as a list of objects with keys:
        "front" (term or question string),
        "back" (clear definition or answer with citation, e.g., [File.pdf, Page 1]).
        """

    prompt = ChatPromptTemplate.from_template("{instruction}\n\nCourse Context:\n{context}")
    chain = prompt | get_llm(temperature=0.1, fast=True) | StrOutputParser()
    raw = chain.invoke({"instruction": instruction, "context": _format_context(docs)}).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


def generate_study_roadmap(
    selected_file: str = "All Documents",
    days: int = 7,
    db_dir: str = DB_DIR,
) -> dict:
    docs, _ = hybrid_retrieve(
        "syllabus modules, chapters, topics, prerequisites, timeline, and learning outcomes",
        k=7,
        selected_file=selected_file,
        db_dir=db_dir,
    )

    instruction = f"""
    Build a {days}-day structured study plan and a clean Mermaid flowchart (`graph TD`) showing how the topics connect, strictly based on the Course Context.
    Return ONLY valid JSON (no markdown fences) with keys:
    "title" (string),
    "mermaid" (valid Mermaid flowchart code starting with `graph TD`, using simple alphanumeric node IDs like A[Topic 1] --> B[Topic 2]),
    "schedule" (list of objects, each with "day" (string), "focus" (string), "tasks" (list of 2-3 actionable tasks with citations)).
    """

    prompt = ChatPromptTemplate.from_template("{instruction}\n\nCourse Context:\n{context}")
    chain = prompt | get_llm(temperature=0.15, fast=False) | StrOutputParser()
    raw = chain.invoke({"instruction": instruction, "context": _format_context(docs)}).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)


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
    Return ONLY valid JSON (no markdown fences) with keys:
    "score" (integer 0 to 100),
    "strengths" (list of strings of what the student got right),
    "gaps" (list of strings of missing details or inaccuracies, with citations),
    "refined_explanation" (a clear, jargon-free 3-4 sentence model explanation grounded in the context with citations).
    """

    prompt = ChatPromptTemplate.from_template(
        "{instruction}\n\nTopic: {topic}\nStudent's Explanation: {student_text}\n\nCourse Context:\n{context}"
    )
    chain = prompt | get_llm(temperature=0.1, fast=False) | StrOutputParser()
    raw = chain.invoke(
        {
            "instruction": instruction,
            "topic": topic,
            "student_text": student_explanation,
            "context": _format_context(docs),
        }
    ).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)
