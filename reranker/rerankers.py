from abc import ABC, abstractmethod
from sentence_transformers import CrossEncoder


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.model.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate["score"] = float(score)
        return sorted(candidates, key=lambda item: item["score"], reverse=True)


class CohereReranker(BaseReranker):
    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        return candidates
