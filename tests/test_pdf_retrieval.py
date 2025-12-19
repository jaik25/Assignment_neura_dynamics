import pytest
from src.langgraph_pipeline import LangGraphPipeline
from src.nodes import pdf_node


class DummyHit:
    def __init__(self, payload):
        self.payload = payload


class DummyQdrant:
    def search(self, vector, top_k=4):
        return [DummyHit({"text": "First snippet"}), DummyHit({"text": "Second snippet"})]


def test_pdf_query_rag(monkeypatch):
    qdrant = DummyQdrant()
    pipeline = LangGraphPipeline(qdrant=qdrant)

    # Ensure summarize_text is mocked to avoid real LLM calls during tests
    monkeypatch.setattr("src.nodes.pdf_node.summarize_text", lambda text: "MOCK_SUMMARY")

    # The pipeline will route to PDF by default for question-like queries
    res = pipeline.run("What does the document say about performance?")
    assert res["mode"] == "pdf"
    assert res["answer"] == "MOCK_SUMMARY"
