from fastapi import HTTPException


class RAGPipelineError(Exception):
    pass


class IngestionError(RAGPipelineError):
    pass


class RetrievalError(RAGPipelineError):
    pass


def to_http_exception(exc: Exception) -> HTTPException:
    return HTTPException(status_code=500, detail=str(exc))
