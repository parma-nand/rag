import re
import unicodedata


class TextProcessor:
    def clean(self, text: str) -> str:
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def normalize(self, text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized

    def remove_header_footer_noise(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines()]
        filtered = [line for line in lines if line and len(line) > 2]
        return "\n".join(filtered)

    def process(self, text: str) -> str:
        text = self.clean(text)
        text = self.normalize(text)
        text = self.remove_header_footer_noise(text)
        return text
