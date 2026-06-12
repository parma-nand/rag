from io import BytesIO
from pypdf import PdfReader


class PDFLoader:
    def load(self, payload: bytes) -> str:
        reader = PdfReader(BytesIO(payload))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
