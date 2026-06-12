from pathlib import Path


class MetadataExtractor:
    def from_filename(self, file_name: str) -> dict[str, str]:
        path = Path(file_name)
        return {"file_name": path.name, "extension": path.suffix.lower()}
