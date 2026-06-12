class Deduplicator:
    def deduplicate_chunks(self, chunks: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for chunk in chunks:
            if chunk not in seen:
                seen.add(chunk)
                unique.append(chunk)
        return unique
