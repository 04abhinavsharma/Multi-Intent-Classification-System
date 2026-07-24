"""OCR-capable document ingestion and RAG pipeline for the doc_qa domain.

Supports PDF (text extraction with pytesseract OCR fallback for scanned pages),
Word (.docx), and plain text (.txt) files. Documents are chunked and embedded
using the same all-MiniLM-L6-v2 model as the intent classifier. Retrieval is
cosine similarity over an in-memory numpy array; the store is ephemeral and
re-populated each run.

DocQAAgent implements the LLMClient protocol so it can be injected into the
Dispatcher as a drop-in replacement for LeoAgentClient:

    store = DocQAStore()
    store.ingest("report.pdf")
    agent = DocQAAgent(store)
    dispatcher = Dispatcher(clients={"doc_qa": agent})

The agent sends retrieved context + question to a local LangGraph doc_qa script
and returns {"output": "<answer>"} to match AgentOutput.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
from pydantic import BaseModel

from techathon.graph.langgraph_scripts import LangGraphAgentClient
from techathon.llm import LLMClient

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_OCR_MIN_CHARS_PER_PAGE = 50  # pages below this threshold trigger OCR fallback
_CHUNK_WORDS = 400
_CHUNK_OVERLAP = 50


class DocumentChunk(BaseModel):
    text: str
    source: str
    page: Optional[int]
    chunk_index: int


class DocQAStore:
    """In-memory document store: ingest files, chunk, embed, retrieve."""

    def __init__(self, model_name: str = _MODEL_NAME):
        self._model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._chunks: list[DocumentChunk] = []
        self._embeddings: Optional[np.ndarray] = None  # shape (N, D)

    @property
    def model(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # deferred heavy import
            self._model = SentenceTransformer(self._model_name)
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, path: str | Path) -> int:
        """Load, chunk, and embed a document. Returns the number of new chunks added."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            page_texts = self._load_pdf(path)
        elif suffix in (".docx", ".doc"):
            page_texts = self._load_docx(path)
        elif suffix in (".txt", ".md", ".rst", ""):
            page_texts = self._load_txt(path)
        else:
            raise ValueError(
                f"Unsupported file type '{suffix}'. Supported: .pdf, .docx, .doc, .txt, .md, .rst"
            )

        new_chunks: list[DocumentChunk] = []
        for page_idx, text in enumerate(page_texts):
            page_num = page_idx + 1 if len(page_texts) > 1 else None
            new_chunks.extend(self._chunk(text, source=path.name, page=page_num))

        if not new_chunks:
            return 0

        new_vecs = np.asarray(
            self.model.encode([c.text for c in new_chunks], normalize_embeddings=True)
        )
        if self._embeddings is None:
            self._embeddings = new_vecs
        else:
            self._embeddings = np.vstack([self._embeddings, new_vecs])

        self._chunks.extend(new_chunks)
        return len(new_chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[DocumentChunk]:
        """Return the top_k most relevant chunks for query."""
        if not self._chunks or self._embeddings is None:
            return []
        q_vec = np.asarray(self.model.encode([query], normalize_embeddings=True))[0]
        scores = self._embeddings @ q_vec  # cosine sim (vectors are L2-normalized)
        k = min(top_k, len(self._chunks))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [self._chunks[i] for i in top_indices]

    @property
    def document_count(self) -> int:
        return len({c.source for c in self._chunks})

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_pdf(self, path: Path) -> list[str]:
        """Extract text page-by-page; fall back to OCR for sparse pages."""
        try:
            import pdfplumber
        except ImportError as exc:
            raise ImportError(
                "pdfplumber is required for PDF support. Run: pip install pdfplumber"
            ) from exc

        page_texts: list[str] = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if len(text.strip()) < _OCR_MIN_CHARS_PER_PAGE:
                    text = self._ocr_pdf_page(path, page.page_number - 1) or text
                page_texts.append(text)
        return page_texts

    def _ocr_pdf_page(self, path: Path, page_index: int) -> str:
        """Rasterize a single PDF page and run Tesseract OCR on it."""
        try:
            from pdf2image import convert_from_path
            import pytesseract
        except ImportError as exc:
            raise ImportError(
                "pdf2image and pytesseract are required for OCR. "
                "Run: pip install pdf2image pytesseract  "
                "(also install the Tesseract binary: https://github.com/tesseract-ocr/tesseract)"
            ) from exc

        images = convert_from_path(str(path), first_page=page_index + 1, last_page=page_index + 1)
        if not images:
            return ""
        return pytesseract.image_to_string(images[0])

    def _load_docx(self, path: Path) -> list[str]:
        try:
            import docx
        except ImportError as exc:
            raise ImportError(
                "python-docx is required for Word support. Run: pip install python-docx"
            ) from exc

        doc = docx.Document(str(path))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [full_text]

    def _load_txt(self, path: Path) -> list[str]:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [f.read()]

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def _chunk(self, text: str, source: str, page: Optional[int]) -> list[DocumentChunk]:
        words = re.split(r"\s+", text.strip())
        words = [w for w in words if w]
        if not words:
            return []

        chunks: list[DocumentChunk] = []
        start = 0
        while start < len(words):
            end = min(start + _CHUNK_WORDS, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    source=source,
                    page=page,
                    chunk_index=len(chunks),
                )
            )
            if end == len(words):
                break
            start = end - _CHUNK_OVERLAP
        return chunks


class DocQAAgent:
    """RAG pipeline: retrieve relevant chunks then call a local script to answer.

    Implements the LLMClient protocol so it can be injected into the Dispatcher:

        dispatcher = Dispatcher(clients={"doc_qa": DocQAAgent(store)})

    When used standalone, call ``answer()`` directly.
    """

    def __init__(self, store: DocQAStore, llm: LLMClient | None = None, top_k: int = 5):
        self._store = store
        self._top_k = top_k
        if llm is None:
            self._llm = LangGraphAgentClient("doc_qa")
        else:
            self._llm = llm

    async def answer(self, question: str) -> str:
        """Retrieve context, build prompt, call LLM, return answer string."""
        chunks = self._store.retrieve(question, top_k=self._top_k)
        if not chunks:
            context = "(No documents have been ingested yet.)"
        else:
            context_parts: list[str] = []
            for i, chunk in enumerate(chunks, 1):
                loc = f"{chunk.source}"
                if chunk.page is not None:
                    loc += f" p.{chunk.page}"
                context_parts.append(f"[{i}] {loc}\n{chunk.text}")
            context = "\n\n".join(context_parts)

        prompt = json.dumps(
            {"context": context, "question": question},
            ensure_ascii=False,
        )

        raw = await self._llm.structured(prompt, {})
        # Validate against AgentOutput contract ({"output": str})
        from techathon.dispatcher.dispatcher import AgentOutput
        agent_out = AgentOutput.model_validate(raw)
        return agent_out.output

    # ------------------------------------------------------------------
    # LLMClient protocol — makes DocQAAgent injectable into the Dispatcher
    # ------------------------------------------------------------------

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        """Satisfy the LLMClient protocol. The `prompt` received here is the
        Dispatcher's task string (after {{tN.output}} substitution). We treat it
        as the question and return {"output": "<answer>"} matching AgentOutput.
        """
        answer = await self.answer(prompt)
        return {"output": answer}
