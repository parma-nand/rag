from io import BytesIO
import docx


class DOCXLoader:
    def load(self, payload: bytes) -> str:
        document = docx.Document(BytesIO(payload))
        return "\n".join(p.text for p in document.paragraphs if p.text)
