raise ImportError("This module was replaced by src.vectorstore. Import from src.vectorstore instead.")
        QdrantClient = None
        rest = None


    class QdrantWrapper:
        def __init__(self):
            if QdrantClient is None:
                raise RuntimeError("qdrant-client not available")
            self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

        def ensure_collection(self, vector_size: int):
            try:
                collections = self.client.get_collections()
                names = [c.name for c in collections.collections]
                if QDRANT_COLLECTION in names:
                    return
            except Exception:
                pass

            try:
                self.client.create_collection(
                    collection_name=QDRANT_COLLECTION,
                    vectors_config=rest.VectorParams(size=vector_size, distance=rest.Distance.COSINE),
                )
            except Exception:
                pass

        def upsert_documents(self, vectors: List[List[float]], metadatas: List[dict], ids: List[str]):
            points = []
            for _id, vec, meta in zip(ids, vectors, metadatas):
                points.append(rest.PointStruct(id=_id, vector=vec, payload=meta))
            self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)

        def search(self, vector: List[float], top_k: int = 4):
            hits = self.client.search(collection_name=QDRANT_COLLECTION, query_vector=vector, limit=top_k)
            return hits


    class LocalVectorStore:
        """A simple local vector store fallback using numpy vectors and cosine similarity.

        Methods mirror the QdrantWrapper methods used in the project.
        """

        def __init__(self):
            self.vectors = []  # list of numpy arrays
            self.metadatas = []
            self.ids = []

        def ensure_collection(self, vector_size: int):
            # nothing to do for local store
            return

        def upsert_documents(self, vectors: List[List[float]], metadatas: List[dict], ids: List[str]):
            for _id, vec, meta in zip(ids, vectors, metadatas):
                self.ids.append(_id)
                self.vectors.append(np.array(vec, dtype=float))
                self.metadatas.append(meta)

        def search(self, vector: List[float], top_k: int = 4):
            if not self.vectors:
                return []
            q = np.array(vector, dtype=float)
            mat = np.vstack(self.vectors)
            # cosine similarity
            q_norm = np.linalg.norm(q)
            mat_norm = np.linalg.norm(mat, axis=1)
            # avoid div by zero
            denom = (mat_norm * q_norm)
            denom[denom == 0] = 1e-9
            sims = (mat @ q) / denom
            idx = np.argsort(-sims)[:top_k]
            # return objects with payload compatibility
            results = []
            for i in idx:
                results.append(type("H", (), {"payload": self.metadatas[i], "score": float(sims[i])}))
            return results


    def get_vector_store() -> object:
        """Return a vector-store instance: QdrantWrapper if available and reachable,
        otherwise LocalVectorStore fallback.
        """
        if QdrantClient is not None:
            try:
                store = QdrantWrapper()
                # quick health check
                try:
                    _ = store.client.get_collections()
                except Exception:
                    # fallback to local store if unreachable
                    logging.info("Qdrant client installed but server unreachable; using local store")
                    return LocalVectorStore()
                return store
            except Exception:
                return LocalVectorStore()
        return LocalVectorStore()
