from abc import ABC, abstractmethod
from pathlib import Path
from PIL import Image

from ingestion.docx_loader import DOCXLoader
from ingestion.ocr_loader import OCRLoader
from ingestion.pdf_loader import PDFLoader
from ingestion.text_loader import TextLoader


class BaseLoader(ABC):
    @abstractmethod
    def load(self, file_name: str, payload: bytes) -> str:
        raise NotImplementedError


class ImageLoader(BaseLoader):
    def __init__(self, ocr_loader: OCRLoader):
        self.ocr_loader = ocr_loader

    def load(self, file_name: str, payload: bytes) -> str:
        image = Image.open(BytesIO(payload)).convert("RGB")
        return self.ocr_loader.extract_from_image(image)


class LoaderFactory:
    def __init__(self, ocr_loader: OCRLoader):
        self._ocr_loader = ocr_loader

    def for_file(self, file_name: str) -> BaseLoader:
        suffix = Path(file_name).suffix.lower()
        if suffix == ".pdf":
            return PDFLoaderAdapter()
        if suffix == ".docx":
            return DOCXLoaderAdapter()
        if suffix == ".txt":
            return TXTLoaderAdapter()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".tiff"}:
            return ImageLoader(self._ocr_loader)
        raise ValueError(f"Unsupported file format: {suffix}")


class PDFLoaderAdapter(BaseLoader):
    def __init__(self):
        self.loader = PDFLoader()

    def load(self, file_name: str, payload: bytes) -> str:
        return self.loader.load(payload)


class DOCXLoaderAdapter(BaseLoader):
    def __init__(self):
        self.loader = DOCXLoader()

    def load(self, file_name: str, payload: bytes) -> str:
        return self.loader.load(payload)


class TXTLoaderAdapter(BaseLoader):
    def __init__(self):
        self.loader = TextLoader()

    def load(self, file_name: str, payload: bytes) -> str:
        return self.loader.load(payload)
