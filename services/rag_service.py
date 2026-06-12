from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from app.api.schemas import AskResponse, ChunkHit
from app.config.settings import Settings
from app.core.logging import get_logger
from chunking.strategies import RecursiveChunkStrategy, SemanticChunkStrategy, SlidingWindowChunkStrategy, TokenChunkStrategy
from embeddings.providers import build_embedding_provider
from evaluation.ragas_eval import RAGASEvaluator
from ingestion.loaders import LoaderFactory
from ingestion.ocr_loader import OCRLoader
from processing.pipeline import TextProcessor
from reranker.rerankers import CohereReranker, CrossEncoderReranker
from retrieval.pipeline import RetrievalPipeline
from vectorstore.store import VectorStoreRepository

logger = get_logger(__name__)


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ocr_loader = OCRLoader()
        self.loader_factory = LoaderFactory(self.ocr_loader)
        self.processor = TextProcessor()
        self.chunker = self._build_chunker()
        self.embedding_provider = build_embedding_provider(settings)
        self.embedding_client = self.embedding_provider.client()
        self.store = VectorStoreRepository(settings, self.embedding_client)
        self.reranker = self._build_reranker()
        self.retrieval = RetrievalPipeline(self.store, self.reranker)
        self.retrieval.preload_sparse_index()
        self.llm = ChatOpenAI(model=settings.model_name, api_key=settings.openai_api_key)

        # Wire evaluator into the pipeline so it can call self.ask()
        self.evaluator = RAGASEvaluator()
        self.evaluator.set_pipeline(self)

    def _build_chunker(self):
        if self.settings.chunk_strategy == "sliding_window":
            return SlidingWindowChunkStrategy(self.settings.chunk_size, self.settings.chunk_overlap)
        if self.settings.chunk_strategy == "token":
            return TokenChunkStrategy(self.settings.chunk_size, self.settings.chunk_overlap)
        if self.settings.chunk_strategy == "semantic":
            return SemanticChunkStrategy(self.settings.chunk_size, self.settings.chunk_overlap)
        return RecursiveChunkStrategy(self.settings.chunk_size, self.settings.chunk_overlap)

    def _build_reranker(self):
        if self.settings.reranker_provider == "cohere":
            return CohereReranker()
        return CrossEncoderReranker(self.settings.cross_encoder_model)

    async def ingest_bytes(self, file_name: str, payload: bytes) -> None:
        loader = self.loader_factory.for_file(file_name)
        raw_text = loader.load(file_name, payload)
        processed = self.processor.process(raw_text)
        chunks = self.chunker.split(processed)
        docs = [
            Document(
                page_content=chunk,
                metadata={"source_file": file_name, "chunk_id": idx, "ext": Path(file_name).suffix.lower()},
            )
            for idx, chunk in enumerate(chunks)
        ]
        self.store.add_documents(docs)
        self.retrieval.update_sparse_index(chunks)
        logger.info("ingestion_completed", file=file_name, chunks=len(chunks))

    async def ingest_file(self, file_path: Path) -> None:
        payload = file_path.read_bytes()
        await self.ingest_bytes(file_path.name, payload)

    async def search(self, query: str, top_k: int | None = None) -> list[ChunkHit]:
        hits = self.retrieval.hybrid_search(query=query, top_k=top_k or self.settings.top_k)
        return [ChunkHit(text=h["text"], score=h["score"], metadata=h.get("metadata", {})) for h in hits]

    async def ask(self, query: str, top_k: int | None = None) -> AskResponse:
        hits = await self.search(query, top_k)
        contexts = [h.text for h in hits]
        joined_context = "\n\n".join(contexts)
        prompt = (
            "You are a grounded RAG assistant. Use only context below.\n\n"
            f"Context:\n{joined_context}\n\nQuestion: {query}\nAnswer:"
        )
        response = await self.llm.ainvoke(prompt)
        return AskResponse(answer=response.content, contexts=contexts, metadata=[h.metadata for h in hits])

    async def evaluate(self) -> dict[str, float]:
        return await self.evaluator.evaluate()