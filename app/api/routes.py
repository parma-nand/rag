from fastapi import APIRouter, Depends, File, UploadFile
from app.api.deps import get_app_settings, get_rag_service
from app.api.schemas import AskRequest, AskResponse, EvaluationResponse, SearchRequest, SearchResponse
from app.config.settings import Settings
from services.rag_service import RAGService
from utils.upload_storage import save_upload_file

router = APIRouter()


@router.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    rag_service: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, str]:
    stored_path = await save_upload_file(
        upload_file=file,
        upload_dir=settings.upload_dir,
        max_size_mb=settings.max_upload_size_mb,
    )
    await rag_service.ingest_file(stored_path)
    return {"message": f"{file.filename} ingested", "stored_path": str(stored_path)}


@router.get("/documents")
async def list_documents(
    rag_service: RAGService = Depends(get_rag_service),
) -> dict:
    sources = rag_service.store.list_sources()
    return {"sources": sources, "count": len(sources)}


@router.delete("/documents/all")
async def delete_all_documents(
    rag_service: RAGService = Depends(get_rag_service),
) -> dict[str, str]:
    rag_service.store.delete_all()
    return {"message": "All documents deleted from vector store"}


@router.delete("/documents/{source_file}")
async def delete_document(
    source_file: str,
    rag_service: RAGService = Depends(get_rag_service),
) -> dict[str, str]:
    rag_service.store.delete_by_source(source_file)
    return {"message": f"Deleted all chunks for '{source_file}'"}


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    results = await rag_service.search(request.query, request.top_k)
    return SearchResponse(results=results)


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> AskResponse:
    return await rag_service.ask(request.query, request.top_k)


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(
    rag_service: RAGService = Depends(get_rag_service),
) -> EvaluationResponse:
    metrics = await rag_service.evaluate()
    return EvaluationResponse(metrics=metrics)