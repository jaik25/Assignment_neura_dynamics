import os
import json
from datetime import datetime
from typing import Optional, Dict

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "artifacts")


class LangSmithEvaluator:
    """A small LangSmith instrumentation wrapper.

    This class writes a local JSONL log of runs and will attempt to call
    the `langsmith` client if available. The purpose is to demonstrate
    evaluation hooks and provide logs/screenshots for LangSmith.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or LANGSMITH_API_KEY
        # lazy import of langsmith client (best-effort)
        self.client = None
        if self.api_key:
            try:
                from langsmith import Client

                self.client = Client(api_key=self.api_key)
            except Exception:
                # best-effort: keep client None if import fails
                self.client = None

        # ensure artifacts folder
        try:
            os.makedirs(os.path.join(os.path.dirname(__file__), "..", "artifacts"), exist_ok=True)
        except Exception:
            pass

    def _local_log(self, payload: Dict):
        path = os.path.join(os.path.dirname(__file__), "..", "artifacts", "langsmith_local_logs.jsonl")
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
        except Exception:
            pass

    def log_run(self, prompt: str, response: str, metadata: Optional[Dict] = None):
        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "prompt": prompt,
            "response": response,
            "metadata": metadata or {},
        }
        # local file log (always)
        self._local_log(payload)

        # best-effort: send to LangSmith client if available
        if self.client:
            try:
                # Attempt to use a common client method if present; different SDK versions vary.
                if hasattr(self.client, "create_run"):
                    self.client.create_run(payload)
                elif hasattr(self.client, "log"):
                    self.client.log(payload)
            except Exception:
                # do not raise; instrumentation should not break primary flows
                pass
