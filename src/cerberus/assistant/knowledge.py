"""Retrieval over the project's own documents and module docstrings, so "how does X work" is answered from text with a
source rather than from a model's memory.

TF-IDF over heading-sized chunks, not embeddings and a vector database. The corpus is about a
dozen Markdown files, scikit-learn is already a dependency, it runs with no network and no key,
and the ranking can be read and tested. A vector store would be the right call at thousands of
documents, or if questions routinely used different words from the text.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from cerberus.common.config import ROOT

DOC_GLOBS = ("README.md", "MODEL_CARD.md", "PROJECT_REPORT.md", "docs/*.md")
MAX_CHUNK_CHARS = 1600
_MIN_SCORE = 0.05


@dataclass(frozen=True)
class Chunk:
    source: str  # "docs/SECURITY.md"
    heading: str
    text: str


def chunk_markdown(source: str, text: str) -> list[Chunk]:
    """Split on headings (ignoring '#' inside code fences), then cap the size on blank lines."""
    sections: list[tuple[str, list[str]]] = [("(intro)", [])]
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"^#{1,4}\s+(.*)", line)
        if match:
            sections.append((match.group(1).strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        piece = ""
        for paragraph in re.split(r"\n\s*\n", body):
            if piece and len(piece) + len(paragraph) > MAX_CHUNK_CHARS:
                chunks.append(Chunk(source, heading, piece.strip()))
                piece = ""
            piece += paragraph[:MAX_CHUNK_CHARS] + "\n\n"
        if piece.strip():
            chunks.append(Chunk(source, heading, piece.strip()))
    return chunks


class DocIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        # The heading is repeated so a section titled after the question outranks one that
        # merely mentions it.
        self._matrix = (
            self._vectorizer.fit_transform([f"{c.heading} {c.heading} {c.text}" for c in chunks])
            if chunks
            else None
        )

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        if self._matrix is None or not query.strip():
            return []
        scores = linear_kernel(self._vectorizer.transform([query]), self._matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in ranked if scores[i] >= _MIN_SCORE]


def docstring_chunks(root: Path = ROOT) -> list[Chunk]:
    """Each module's docstring, which in this repo is where the code explains itself. It is what
    the engine actually does, where the design documents say what it was meant to do."""
    chunks: list[Chunk] = []
    for path in sorted((root / "src" / "cerberus").rglob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
        if doc and len(doc) > 200:
            name = path.relative_to(root).as_posix()
            # The file name is the heading: "ring_detector" -> "ring detector".
            heading = f"{path.parent.name} {path.stem}".replace("_", " ")
            chunks += [Chunk(name, heading, c.text) for c in chunk_markdown(name, doc)]
    return chunks


def load_chunks(root: Path = ROOT) -> list[Chunk]:
    chunks: list[Chunk] = docstring_chunks(root)
    for pattern in DOC_GLOBS:
        for path in sorted(root.glob(pattern)):
            chunks += chunk_markdown(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
    return chunks


@lru_cache(maxsize=1)
def default_index() -> DocIndex:
    return DocIndex(load_chunks())
