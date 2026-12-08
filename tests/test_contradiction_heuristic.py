"""The contradiction flag must only fire when passages actually use opposite wording."""

from types import SimpleNamespace

from backend.app.models.schemas import DocumentInfo
from backend.app.services.deep_researcher import DeepResearcherService


def _doc(doc_id, title):
    return DocumentInfo(doc_id=doc_id, filename=f"{doc_id}.pdf", title=title, total_pages=1,
                        chunk_count=1, upload_time="2026-01-01", file_size_bytes=1)


def _chunk(doc_id, title, text):
    return SimpleNamespace(doc_id=doc_id, doc_title=title, page_number=1, text=text)


def _service(text_a, text_b):
    docs = [_doc("a", "Paper A"), _doc("b", "Paper B")]
    store = SimpleNamespace(list_all=lambda: docs)
    retriever = SimpleNamespace(hybrid_search=lambda **kw: [
        (_chunk("a", "Paper A", text_a), 0.01),
        (_chunk("b", "Paper B", text_b), 0.01),
    ])
    return DeepResearcherService(retriever=retriever, store=store)


def test_agreeing_passages_are_not_flagged():
    svc = _service(
        "Our model reaches high accuracy on the benchmark dataset used in this study.",
        "The proposed approach also reports good accuracy on the same benchmark dataset.",
    )
    res = svc.deep_research(topic="accuracy", gemini_api_key="mock")
    assert res.contradictions == []


def test_opposite_wording_is_flagged_for_review():
    svc = _service(
        "Method X gives higher accuracy than the baseline on the benchmark dataset.",
        "In our replication, method X gives lower accuracy than the baseline model.",
    )
    res = svc.deep_research(topic="accuracy", gemini_api_key="mock")
    assert len(res.contradictions) == 1
    assert "Check both sources" in res.contradictions[0].contradiction_nature
