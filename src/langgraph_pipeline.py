from .nodes.weather_node import fetch_weather_for_city
from .nodes.pdf_node import query_pdf, ingest_pdf
from .vectorstore import QdrantWrapper
from .llm import summarize_text
import re


class LangGraphPipeline:
    """Small LangGraph-style orchestrator with a decision node.

    The decision node inspects the user query and routes to weather or PDF retrieval.
    """

    def __init__(self, qdrant: QdrantWrapper = None):
        self.qdrant = qdrant or QdrantWrapper()

    def decision_node(self, query: str) -> str:
        """Decide whether to call weather API (if query mentions weather/city) or PDF retrieval."""
        q = query.lower()
        # simple heuristics: if 'weather' or 'temperature' or 'forecast' -> weather
        if any(k in q for k in ("weather", "temperature", "forecast", "rain", "snow")):
            return "weather"
        # if mentions pdf, document, or has question words and not explicitly weather -> pdf
        if any(k in q for k in ("document", "pdf", "report", "paper", "read", "summarize", "who", "what", "when", "how", "why")):
            return "pdf"
        # fallback: use PDF retrieval
        return "pdf"

    def run(self, query: str, weather_api_key: str | None = None) -> dict:
        node = self.decision_node(query)
        if node == "weather":
            # try to extract a city name using a simple regex
            m = re.search(r"in\s+([A-Za-z\s]+)$", query)
            city = (m.group(1).strip() if m else query)
            data = fetch_weather_for_city(city, api_key=weather_api_key)
            # if the weather node returned an error, propagate it instead of calling LLM
            if isinstance(data, dict) and data.get("error"):
                return {"mode": "weather", "raw": data, "summary": None}
            summary = summarize_text(f"Weather in {data.get('city')}: {data.get('weather')}, {data.get('temp_c')} C")
            return {"mode": "weather", "raw": data, "summary": summary}

        # PDF path can be provided as a keyword like: 'from file path/to/file.pdf' or set up earlier via ingest
        return {"mode": "pdf", "answer": query_pdf(query, self.qdrant)}
