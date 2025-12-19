from src.llm import summarize_text


def test_summarize_text_monotonic(monkeypatch):
    # Monkeypatch the real LLM chain to a deterministic function
    def fake_run(text):
        return "SUMMARY: " + (text[:50].replace('\n', ' '))

    monkeypatch.setattr("src.llm.LLMChain.run", lambda self, **kwargs: fake_run(kwargs.get('text', '')))

    out = summarize_text("This is a long text. " * 10)
    assert out.startswith("SUMMARY:")
