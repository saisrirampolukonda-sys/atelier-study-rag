import os
import json
import time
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
MODEL_NAME = "openai/gpt-oss-120b"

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


def get_llm(temperature: float = 0.2):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets or .env!")
    return ChatGroq(
        model=MODEL_NAME,
        temperature=temperature,
        api_key=api_key,
        max_retries=3,
    )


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


def ingest_pdf(
    pdf_path: str,
    file_bytes: bytes,
    source_name: str = "notes.pdf",
    db_dir: str = DB_DIR,
) -> dict:
    """Ingests PDF into an isolated session directory with SHA-256 deduplication."""
    t0 = time.perf_counter()
    file_hash = _compute_file_hash(file_bytes)
    manifest = load_manifest(db_dir=db_dir)

    if file_hash in manifest:
        return {
            "status": "duplicate",
            "pages": manifest[file_hash]["pages"],
            "chunks": manifest[file_hash]["chunks"],
            "latency_ms": 0,
        }

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    for doc in docs:
        doc.metadata["source_file"] = source_name
        doc.metadata["file_hash"] = file_hash

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)

    Path(db_dir).mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_dir
    )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    manifest[file_hash] = {
        "source_file": source_name,
        "pages": len(docs),
        "chunks": len(chunks),
        "latency_ms": latency_ms,
    }
    save_manifest(manifest, db_dir=db_dir)

    return {
        "status": "indexed",
        "pages": len(docs),
        "chunks": len(chunks),
        "latency_ms": latency_ms,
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
        embedding_function=get_embeddings()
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

    # 1. Dense semantic retrieval
    dense_docs = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    ).invoke(query)

    # 2. Sparse BM25 keyword retrieval over active stored corpus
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
    """Streams a grounded tutor response and returns retrieved chunks + retrieval telemetry."""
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
        "Deep Dive": "Provide an exhaustive, academic-level breakdown with step-by-step reasoning, edge cases, and comparisons."
    }.get(depth, "Give a clear, well-structured explanation.")

    prompt = ChatPromptTemplate.from_template("""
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
    """)

    chain = prompt | get_llm(temperature=0.2) | StrOutputParser()
    stream = chain.stream({
        "style": style_rules,
        "history": history_text,
        "context": _format_context(retrieved_docs),
        "question": question
    })
    return stream, retrieved_docs, telemetry


def evaluate_faithfulness(question: str, answer: str, docs: list) -> dict:
    """LLM-as-a-Judge evaluator scoring groundedness (1-5) and citation accuracy."""
    prompt = ChatPromptTemplate.from_template("""
    Evaluate whether the Answer is strictly supported by the Context without hallucination.
    Return ONLY valid JSON (no markdown fences) with keys:
    "faithfulness_score" (integer 1 to 5, where 5 = 100% grounded in context),
    "unsupported_claims" (integer count of claims not found in context),
    "verdict" (short 1-sentence justification).

    Question: {question}
    Context: {context}
    Answer: {answer}
    """)
    chain = prompt | get_llm(temperature=0.0) | StrOutputParser()
    raw = chain.invoke({
        "question": question,
        "context": _format_context(docs),
        "answer": answer
    }).strip()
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
    chain = prompt | get_llm(temperature=0.1) | StrOutputParser()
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
    chain = prompt | get_llm(temperature=0.15) | StrOutputParser()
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
    chain = prompt | get_llm(temperature=0.1) | StrOutputParser()
    raw = chain.invoke({
        "instruction": instruction,
        "topic": topic,
        "student_text": student_explanation,
        "context": _format_context(docs)
    }).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(raw)
