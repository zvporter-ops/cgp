"""Retrieval interface and a dependency-free local corpus retriever.

The pipeline does not know where context comes from. Anything with a
``retrieve(query) -> str`` method works: a markdown vault, a vector store, a
database, an API. That seam is what makes CGP usable outside one person's notes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from .confidence import related

_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{2,}")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
    "which", "who", "why", "how", "are", "was", "were", "been", "being", "have",
    "has", "had", "does", "did", "can", "could", "should", "would", "will", "you",
}


class Retriever(Protocol):
    def retrieve(self, query: str) -> str:
        """Return context relevant to the query. Empty string means nothing found."""
        ...


class NullRetriever:
    """Used when no corpus is available. Every query returns nothing."""

    def retrieve(self, query):
        return ""


def _words(text):
    return {word.lower() for word in _WORD.findall(text)} - _STOP


class TextCorpusRetriever:
    """Rank markdown/text files by word overlap with the query.

    Deliberately lexical: no embeddings, no model, no index to build. Good enough to
    answer "does this corpus contain material about the query", which is the only
    question the pipeline needs answered.
    """

    def __init__(self, root, extensions=(".md", ".txt"), top_k=3, max_chars=6000):
        self.root = Path(root)
        self.extensions = tuple(extensions)
        self.top_k = top_k
        self.max_chars = max_chars
        self._documents = self._load()

    def _load(self):
        documents = []
        if not self.root.is_dir():
            return documents
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.extensions:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            documents.append((path, text))
        return documents

    def score(self, query):
        query_words = _words(query)
        scored = []
        for path, text in self._documents:
            words = _words(text)
            # Word-form aware: a document about "rollback" is relevant to a query
            # asking to "roll back". Exact token matching returns nothing there.
            hits = sum(1 for word in query_words
                       if any(related(word, candidate) for candidate in words))
            overlap = hits / max(len(query_words), 1)
            scored.append((overlap, path, text))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def retrieve(self, query):
        scored = [item for item in self.score(query) if item[0] > 0]
        if not scored:
            return ""
        chunks = []
        budget = self.max_chars
        for overlap, path, text in scored[: self.top_k]:
            if budget <= 0:
                break
            chunk = f"## SOURCE: {path.name}\n{text[:budget]}"
            chunks.append(chunk)
            budget -= len(chunk)
        return "\n\n".join(chunks)
