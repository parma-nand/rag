class TextLoader:
    def load(self, payload: bytes) -> str:
        return payload.decode("utf-8", errors="ignore")
