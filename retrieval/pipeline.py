from typing import Any
from rank_bm25 import BM25Okapi
import logging

from reranker.rerankers import BaseReranker
from vectorstore.store import VectorStoreRepository

logger = logging.getLogger(__name__)


class RetrievalPipeline:

    def __init__(self, store: VectorStoreRepository, reranker: BaseReranker):
        self.store = store
        self.reranker = reranker
        self._bm25_corpus: list[str] = []

    # ------------------------------------------------------------------
    # Sparse index management
    # ------------------------------------------------------------------

    def update_sparse_index(self, chunks: list[str]) -> None:
        """Add new chunks to the in-memory BM25 corpus."""
        self._bm25_corpus.extend(chunks)
        logger.info("bm25_corpus_updated total=%d", len(self._bm25_corpus))

    def preload_sparse_index(self) -> None:
        """Rebuild BM25 corpus from Qdrant on startup so it survives restarts."""
        if not hasattr(self.store, "_client") or self.store._client is None:
            logger.warning("preload_sparse_index: no Qdrant client available, skipping.")
            return

        all_chunks: list[str] = []
        offset = None

        try:
            while True:
                records, offset = self.store._client.scroll(
                    collection_name=self.store.settings.vector_db_collection,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    payload = record.payload or {}
                    # LangChain stores chunk text under "page_content"
                    text = payload.get("page_content") or payload.get("text", "")
                    if text:
                        all_chunks.append(text)
                if offset is None:
                    break

            self._bm25_corpus = all_chunks
            logger.info("bm25_preloaded chunks=%d", len(all_chunks))

        except Exception as exc:
            logger.warning("preload_sparse_index failed: %s", exc)

    # ------------------------------------------------------------------
    # Search methods
    # ------------------------------------------------------------------

    def _sparse_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if not self._bm25_corpus:
            logger.warning("sparse_search: BM25 corpus is empty, returning no sparse hits.")
            return []

        tokenized_corpus = [doc.split() for doc in self._bm25_corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.split())
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        results = [
            {
                "text": self._bm25_corpus[idx],
                "score": float(score),
                "metadata": {"source": "bm25"},
            }
            for idx, score in ranked
        ]
        logger.info("sparse_search query=%r hits=%d", query[:60], len(results))
        return results

    def dense_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        hits = self.store.similarity_search(query=query, k=top_k)
        results = [
            {"text": d.page_content, "score": float(s), "metadata": d.metadata}
            for d, s in hits
        ]
        logger.info("dense_search query=%r hits=%d", query[:60], len(results))
        return results

    def hybrid_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        dense_hits = self.dense_search(query, top_k)
        sparse_hits = self._sparse_search(query, top_k)

        logger.info(
            "hybrid_search dense=%d sparse=%d before_rerank=%d",
            len(dense_hits),
            len(sparse_hits),
            len(dense_hits) + len(sparse_hits),
        )

        merged = dense_hits + sparse_hits
        reranked = self.reranker.rerank(query=query, candidates=merged)

        # Log top reranked chunks for debugging retrieval quality
        for i, hit in enumerate(reranked[:top_k]):
            logger.info(
                "reranked[%d] score=%.4f text=%s",
                i,
                hit.get("score", 0.0),
                hit["text"][:120].replace("\n", " "),
            )

        return reranked[:top_k]