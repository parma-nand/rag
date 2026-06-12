from typing import Any
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS, Chroma
from langchain_qdrant import QdrantVectorStore as LCQdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from qdrant_client.http.exceptions import UnexpectedResponse
from app.config.settings import Settings


class VectorStoreRepository:
    def __init__(self, settings: Settings, embedding_client):
        self.settings = settings
        self.embedding_client = embedding_client
        self._client: QdrantClient | None = None  # only set for qdrant
        self._store = self._build_store()

    def _build_store(self):
        provider = self.settings.vector_db.lower()
        if provider == "faiss":
            return FAISS.from_texts(["bootstrap"], self.embedding_client)
        if provider == "chroma":
            return Chroma(
                collection_name=self.settings.vector_db_collection,
                embedding_function=self.embedding_client,
                persist_directory="./.chroma",
            )
        if provider == "qdrant":
            self._client = QdrantClient(url=self.settings.vector_db_url)
            collection_name = self.settings.vector_db_collection
            try:
                self._client.get_collection(collection_name=collection_name)
            except UnexpectedResponse:
                self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=rest.VectorParams(
                        size=self.settings.embedding_dim,
                        distance=rest.Distance.COSINE,
                    ),
                )
            return LCQdrant(
                client=self._client,
                collection_name=collection_name,
                embedding=self.embedding_client,
            )

    def add_documents(self, documents: list[Document]) -> None:
        self._store.add_documents(documents)

    def similarity_search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        return self._store.similarity_search_with_score(query, k=k)

    def metadata_search(self, query: str, k: int = 5, where: dict[str, Any] | None = None):
        if hasattr(self._store, "similarity_search"):
            return self._store.similarity_search(query=query, k=k, filter=where)
        return []

    # ------------------------------------------------------------------
    # Delete by source file name
    # ------------------------------------------------------------------
    def delete_by_source(self, source_file: str) -> int:
        """Delete all chunks whose metadata.source_file matches source_file.
        Returns the number of points deleted."""
        provider = self.settings.vector_db.lower()

        if provider == "qdrant" and self._client:
            collection_name = self.settings.vector_db_collection
            result = self._client.delete(
                collection_name=collection_name,
                points_selector=rest.FilterSelector(
                    filter=rest.Filter(
                        must=[
                            rest.FieldCondition(
                                key="metadata.source_file",
                                match=rest.MatchValue(value=source_file),
                            )
                        ]
                    )
                ),
            )
            return result.operation_id or 0

        if provider == "chroma":
            self._store.delete(where={"source_file": source_file})
            return -1  # chroma doesn't return count

        # FAISS has no built-in delete — rebuild without the source
        if provider == "faiss":
            raise NotImplementedError("FAISS does not support document deletion.")

        return 0

    # ------------------------------------------------------------------
    # Delete ALL documents (wipe collection)
    # ------------------------------------------------------------------
    def delete_all(self) -> None:
        """Wipe the entire collection and recreate it empty."""
        provider = self.settings.vector_db.lower()

        if provider == "qdrant" and self._client:
            collection_name = self.settings.vector_db_collection
            self._client.delete_collection(collection_name=collection_name)
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=rest.VectorParams(
                    size=self.settings.embedding_dim,
                    distance=rest.Distance.COSINE,
                ),
            )
            # Reinitialise the LangChain wrapper
            self._store = LCQdrant(
                client=self._client,
                collection_name=collection_name,
                embedding=self.embedding_client,
            )
            return

        if provider == "chroma":
            self._store.delete_collection()
            self._store = Chroma(
                collection_name=self.settings.vector_db_collection,
                embedding_function=self.embedding_client,
                persist_directory="./.chroma",
            )
            return

        raise NotImplementedError("Delete-all not supported for FAISS.")

    # ------------------------------------------------------------------
    # List ingested source files
    # ------------------------------------------------------------------
    def list_sources(self) -> list[str]:
        """Return unique source_file names currently in the collection."""
        provider = self.settings.vector_db.lower()

        if provider == "qdrant" and self._client:
            collection_name = self.settings.vector_db_collection
            sources: set[str] = set()
            offset = None
            while True:
                records, offset = self._client.scroll(
                    collection_name=collection_name,
                    scroll_filter=None,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    src = (record.payload or {}).get("metadata", {}).get("source_file")
                    if src:
                        sources.add(src)
                if offset is None:
                    break
            return sorted(sources)

        if provider == "chroma":
            result = self._store.get(include=["metadatas"])
            sources = {m.get("source_file") for m in result["metadatas"] if m.get("source_file")}
            return sorted(sources)

        return []