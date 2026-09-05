"""
Service Adapter for Research Mind AI Frontend.
Supports dual-mode execution:
1. API Mode: Communicates with FastAPI backend over HTTP (e.g., Docker Compose, Production Server).
2. Embedded Mode: Executes RAG, indexing, and research services directly in-process
   (e.g., Streamlit Community Cloud, standalone local demo).
"""

import io
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Tuple
import requests

# Ensure project root is in sys.path so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def get_gemini_api_key() -> str:
    """
    Retrieves Gemini API Key in order of precedence:
    1. Streamlit Secrets (st.secrets["GEMINI_API_KEY"] on Streamlit Community Cloud)
    2. Environment Variable (os.getenv("GEMINI_API_KEY"))
    """
    try:
        import streamlit as st

        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if key:
                return key
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def is_api_backend_available(url: str) -> bool:
    """Checks if a remote or local FastAPI backend is responding on /health."""
    if not url:
        return False
    try:
        r = requests.get(f"{url.rstrip('/')}/health", timeout=1.0)
        return r.status_code == 200
    except Exception:
        return False


def get_deployment_mode() -> Tuple[str, str]:
    """
    Determines whether to run in 'api' mode or 'embedded' mode.
    Returns: (mode, backend_url)
    """
    forced_mode = os.getenv("DEPLOYMENT_MODE", "").strip().lower()
    if forced_mode in ("embedded", "demo"):
        return "embedded", ""
    if forced_mode == "api":
        backend_url = os.getenv("BACKEND_URL", "http://127.0.0.1:8000/api")
        return "api", backend_url

    backend_url = os.getenv("BACKEND_URL", "").strip()
    if backend_url and is_api_backend_available(backend_url):
        return "api", backend_url

    # Check default local port
    default_local_url = "http://127.0.0.1:8000/api"
    if is_api_backend_available(default_local_url):
        return "api", default_local_url

    # Default fallback for Streamlit Community Cloud and standalone demos
    return "embedded", ""


# ==============================================================================
# Unified Adapter Methods
# ==============================================================================


def check_health() -> Tuple[bool, dict]:
    """Checks system health and returns metadata including active deployment mode."""
    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            r = requests.get(f"{backend_url.rstrip('/')}/health", timeout=3)
            if r.status_code == 200:
                data = r.json()
                data["mode"] = "api"
                data["backend_url"] = backend_url
                return True, data
            return False, {"mode": "api", "backend_url": backend_url, "error": f"HTTP {r.status_code}"}
        except Exception as e:
            return False, {"mode": "api", "backend_url": backend_url, "error": str(e)}

    # Embedded mode
    try:
        from backend.app.core.config import settings
        from backend.app.services.document_store import document_store
        from backend.app.services.hybrid_retriever import hybrid_retriever

        settings.ensure_directories()
        total_docs = len(document_store.list_all())
        total_chunks = len(hybrid_retriever.all_chunks)
        return True, {
            "status": "healthy",
            "mode": "embedded",
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "total_documents": total_docs,
            "total_chunks": total_chunks,
        }
    except Exception as e:
        return False, {"mode": "embedded", "error": str(e)}


def get_documents() -> list[dict]:
    """Fetches all indexed documents and metadata."""
    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            r = requests.get(f"{backend_url.rstrip('/')}/documents", timeout=5)
            return r.json() if r.status_code == 200 else []
        except Exception:
            return []

    # Embedded mode
    try:
        from backend.app.services.document_store import document_store

        return [doc.model_dump() for doc in document_store.list_all()]
    except Exception:
        return []


def upload_pdf(uploaded_file: Any) -> Tuple[bool, Any]:
    """
    Parses and indexes an uploaded PDF document.
    uploaded_file must have .name and .getvalue().
    """
    if not uploaded_file.name.lower().endswith(".pdf"):
        return False, "Unsupported file format. Please upload a standard PDF (.pdf) document."

    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            r = requests.post(f"{backend_url.rstrip('/')}/upload", files=files, timeout=90)
            if r.status_code in (200, 201):
                return True, r.json()
            return False, r.json().get("detail", "Upload failed.")
        except Exception as e:
            return False, str(e)

    # Embedded mode
    try:
        from backend.app.core.config import settings
        from backend.app.services.document_store import document_store
        from backend.app.services.hybrid_retriever import hybrid_retriever
        from backend.app.services.pdf_parser import pdf_parser

        settings.ensure_directories()
        doc_id = str(uuid.uuid4())[:8]
        save_path = Path(settings.UPLOAD_DIR) / f"{doc_id}_{uploaded_file.name}"

        # Persist bytes to local storage
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        doc_info, chunks = pdf_parser.parse_pdf(
            file_obj=save_path,
            filename=uploaded_file.name,
            doc_id=doc_id,
        )

        hybrid_retriever.add_chunks(chunks)
        document_store.add(doc_info)

        return True, {
            "doc_id": doc_info.doc_id,
            "filename": doc_info.filename,
            "title": doc_info.title,
            "pages_processed": doc_info.total_pages,
            "chunks_created": doc_info.chunk_count,
            "message": f"Successfully indexed '{doc_info.title}' across {doc_info.total_pages} pages.",
        }
    except Exception as e:
        return False, f"Failed to parse and index PDF: {e}"


def delete_document(doc_id: str) -> bool:
    """Deletes a document and its indexed chunks."""
    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            r = requests.delete(f"{backend_url.rstrip('/')}/documents/{doc_id}", timeout=10)
            return r.status_code == 200
        except Exception:
            return False

    # Embedded mode
    try:
        from backend.app.services.document_store import document_store
        from backend.app.services.hybrid_retriever import hybrid_retriever

        doc = document_store.get(doc_id)
        if not doc:
            return False
        hybrid_retriever.delete_document(doc_id)
        document_store.delete(doc_id)
        return True
    except Exception:
        return False


def query_rag(
    query_text: str,
    doc_ids: list[str] | None = None,
    api_key: str | None = None,
    history: list[dict] | None = None,
    top_k: int = 6,
) -> Tuple[bool, Any]:
    """Executes hybrid retrieval and generates a grounded RAG response."""
    if not query_text or not query_text.strip():
        return False, "Query cannot be empty."

    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            payload = {
                "query": query_text,
                "doc_ids": doc_ids or None,
                "gemini_api_key": api_key or None,
                "conversation_history": history or [],
                "top_k": top_k,
            }
            r = requests.post(f"{backend_url.rstrip('/')}/query", json=payload, timeout=60)
            if r.status_code == 200:
                return True, r.json()
            return False, r.json().get("detail", "Query execution failed.")
        except Exception as e:
            return False, str(e)

    # Embedded mode
    try:
        from backend.app.services.rag_engine import rag_engine

        response = rag_engine.query(
            query=query_text,
            doc_ids=doc_ids or None,
            gemini_api_key=api_key or None,
            conversation_history=history or None,
            top_k=top_k,
        )
        return True, response.model_dump()
    except Exception as e:
        return False, f"RAG query failed: {e}"


def compare_documents(
    doc_ids: list[str],
    dimensions: list[str] | None = None,
    api_key: str | None = None,
) -> Tuple[bool, Any]:
    """Generates a cross-document comparative analysis matrix."""
    if not doc_ids or len(doc_ids) < 2:
        return False, "Please select at least two papers to compare."

    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            payload = {
                "doc_ids": doc_ids,
                "dimensions": dimensions,
                "gemini_api_key": api_key or None,
            }
            r = requests.post(f"{backend_url.rstrip('/')}/compare", json=payload, timeout=90)
            if r.status_code == 200:
                return True, r.json()
            return False, r.json().get("detail", "Comparison failed.")
        except Exception as e:
            return False, str(e)

    # Embedded mode
    try:
        from backend.app.services.document_store import document_store
        from backend.app.services.rag_engine import rag_engine

        docs = []
        for did in doc_ids:
            doc = document_store.get(did)
            if doc:
                docs.append(doc)

        if len(docs) < 2:
            return False, "Could not find all selected documents in registry."

        comparison = rag_engine.compare_documents(
            docs=docs,
            dimensions=dimensions,
            gemini_api_key=api_key or None,
        )
        return True, comparison.model_dump()
    except Exception as e:
        return False, f"Comparison failed: {e}"


def extract_bibtex(doc_id: str) -> Tuple[bool, Any]:
    """Generates standard BibTeX citation entry for a document."""
    if not doc_id:
        return False, "Document ID is required."

    mode, backend_url = get_deployment_mode()

    if mode == "api":
        try:
            r = requests.post(f"{backend_url.rstrip('/')}/extract-bibtex", json={"doc_id": doc_id}, timeout=20)
            if r.status_code == 200:
                return True, r.json()
            return False, r.json().get("detail", "BibTeX extraction failed.")
        except Exception as e:
            return False, str(e)

    # Embedded mode
    try:
        from backend.app.services.document_store import document_store
        from backend.app.services.rag_engine import rag_engine

        doc_info = document_store.get(doc_id)
        if not doc_info:
            return False, f"Document '{doc_id}' not found."

        bibtex_res = rag_engine.extract_bibtex(doc_info)
        return True, bibtex_res.model_dump()
    except Exception as e:
        return False, f"BibTeX extraction failed: {e}"
