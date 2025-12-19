import os
from src.langsmith import LangSmithEvaluator


def test_langsmith_local_log(tmp_path, monkeypatch):
    # Point artifacts folder to a temp directory to avoid workspace pollution
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    # create evaluator
    e = LangSmithEvaluator(api_key="")
    # call log
    e.log_run(prompt="Hello", response="Hi there", metadata={"test": True})
    # check the local log file exists
    log_file = os.path.join(os.path.dirname(__file__), "..", "artifacts", "langsmith_local_logs.jsonl")
    assert os.path.exists(log_file)
    # read last line and assert it contains prompt
    with open(log_file, "r", encoding="utf-8") as fh:
        lines = fh.read().strip().splitlines()
    assert any("Hello" in l for l in lines)
