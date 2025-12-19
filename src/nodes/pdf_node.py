from typing import List
from ..utils.pdf_loader import load_pdf_text, chunk_text
from ..llm import get_embedder, summarize_text
from ..vectorstore import QdrantWrapper
from ..config import QDRANT_COLLECTION
import uuid
import logging


def ingest_pdf(path: str, qdrant: QdrantWrapper):
    """Ingest a PDF into Qdrant with embeddings.

    Returns number of chunks ingested. This function is defensive: if embeddings
    fail for any chunk, it continues with others; it also computes vector size
    dynamically and avoids crashing on empty documents.
    """
    text = load_pdf_text(path)
    if not text.strip():
        return 0
    chunks = chunk_text(text)
    if not chunks:
        return 0

    embedder = get_embedder()
    vectors = []
    metadatas = []
    ids = []
    for c in chunks:
        try:
            v = embedder.embed_documents([c])
            if isinstance(v, list) and v:
                vectors.append(v[0])
                metadatas.append({"text": c[:500]})
                ids.append(str(uuid.uuid4()))
        except Exception as e:
            logging.warning("Embedding failed for a chunk: %s", e)
            continue

    if not vectors:
        return 0

    vector_size = len(vectors[0])
    qdrant.ensure_collection(vector_size=vector_size)
    qdrant.upsert_documents(vectors=vectors, metadatas=metadatas, ids=ids)
    return len(vectors)


def query_pdf(query: str, qdrant: QdrantWrapper, top_k: int = 4) -> str:
    embedder = get_embedder()
    try:
        qv = embedder.embed_query(query)
    except Exception:
        # fallback: embed the query as a single-document embedding
        qv_list = embedder.embed_documents([query])
        qv = qv_list[0] if qv_list else []

    if not qv:
        return "(no embeddings available to search)"

    hits = qdrant.search(qv, top_k=top_k)
    snippets = []
    for h in hits:
        payload = getattr(h, "payload", None) or getattr(h, "extras", None) or h.payload
        text = payload.get("text") if isinstance(payload, dict) else ""
        snippets.append(text)
    joined = "\n\n".join([s for s in snippets if s])
    if not joined:
        return "(no relevant passages found)"
    return summarize_text(joined)
