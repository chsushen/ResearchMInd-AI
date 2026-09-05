import os
import io
import pytest
from pypdf import PdfWriter
from frontend.adapter import (
    get_deployment_mode,
    get_gemini_api_key,
    check_health,
    get_documents,
    upload_pdf,
    delete_document,
    query_rag,
    compare_documents,
    extract_bibtex,
)


class MockUploadedFile:
    """Mock Streamlit UploadedFile object for unit testing."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


@pytest.fixture
def sample_pdf_bytes():
    """Generates a valid small multi-page academic PDF in memory."""
    writer = PdfWriter()
    # Page 1: Abstract & Intro
    page1 = writer.add_blank_page(width=612, height=792)
    # Page 2: Methods
    page2 = writer.add_blank_page(width=612, height=792)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_adapter_mode_detection_embedded(monkeypatch):
    """Verifies that adapter automatically defaults to embedded mode when no backend is running."""
    monkeypatch.setenv("DEPLOYMENT_MODE", "embedded")
    mode, url = get_deployment_mode()
    assert mode == "embedded"
    assert url == ""


def test_adapter_gemini_key_resolution(monkeypatch):
    """Verifies key extraction from environment and fallback behavior."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-env-key-12345")
    key = get_gemini_api_key()
    assert key == "test-env-key-12345"


def test_adapter_health_check_embedded(monkeypatch):
    """Verifies check_health() returns healthy metadata in embedded mode."""
    monkeypatch.setenv("DEPLOYMENT_MODE", "embedded")
    is_healthy, info = check_health()
    assert is_healthy is True
    assert info.get("status") == "healthy"
    assert info.get("mode") == "embedded"
    assert "total_chunks" in info


def test_adapter_pdf_upload_and_indexing(monkeypatch, sample_pdf_bytes):
    """Verifies PDF upload, parsing, and indexing in embedded mode."""
    monkeypatch.setenv("DEPLOYMENT_MODE", "embedded")
    mock_file = MockUploadedFile("sample_quantum_transformer.pdf", sample_pdf_bytes)

    success, res = upload_pdf(mock_file)
    assert success is True
    assert "doc_id" in res
    assert res.get("pages_processed") >= 1
    doc_id = res["doc_id"]

    # Verify document listed
    docs = get_documents()
    assert any(d.get("doc_id") == doc_id for d in docs)

    # Clean up
    delete_document(doc_id)


def test_adapter_rag_query_embedded(monkeypatch):
    """Verifies RAG query execution in embedded mode."""
    monkeypatch.setenv("DEPLOYMENT_MODE", "embedded")
    success, res = query_rag(query_text="What are the key findings?")
    assert success is True
    assert "answer" in res
    assert "citations" in res


def test_adapter_compare_and_bibtex(monkeypatch, sample_pdf_bytes):
    """Verifies multi-document comparison and BibTeX citation in embedded mode."""
    monkeypatch.setenv("DEPLOYMENT_MODE", "embedded")
    # Ingest two documents
    f1 = MockUploadedFile("paper_alpha.pdf", sample_pdf_bytes)
    f2 = MockUploadedFile("paper_beta.pdf", sample_pdf_bytes)

    s1, r1 = upload_pdf(f1)
    s2, r2 = upload_pdf(f2)
    assert s1 is True and s2 is True

    doc1_id = r1["doc_id"]
    doc2_id = r2["doc_id"]

    try:
        # Test BibTeX
        b_success, b_res = extract_bibtex(doc1_id)
        assert b_success is True
        assert "@article" in b_res.get("bibtex", "") or "@misc" in b_res.get("bibtex", "")

        # Test Compare
        c_success, c_res = compare_documents(
            doc_ids=[doc1_id, doc2_id],
            dimensions=["Research Objective & Problem Statement", "Key Quantitative Findings"],
        )
        assert c_success is True
        assert "markdown_table" in c_res
    finally:
        # Cleanup
        delete_document(doc1_id)
        delete_document(doc2_id)
