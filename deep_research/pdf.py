"""Turn fetched PDFs into text before they reach the worker's message history.

`web_fetch` hands back a PDF as `BinaryContent`, which is attached to the conversation whole and
re-sent with every later request. A real run over two ~190-page manuals averaged ~160k tokens per
request and spent its entire token budget in 18 requests, answering 2 of 7 sub-questions.

As text, a long document goes through `ToolOutputLimits` like any other long result: it is stored
outside the conversation, and the worker searches it and reads slices with `grep_tool_result` and
`read_tool_result`.

`pdfplumber` is used in layout mode because tables carry much of the value in technical PDFs.
Lighter extractors ran adjacent cells together (`3 | 60 | 3 | 50` became `360350`) or dropped the
gap an empty cell leaves, and a wrong number is worse than a missing one.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import textwrap
import time
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryContent, ToolCallPart, ToolReturn
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai_harness.guardrails import ToolGuardrail

MAX_PAGES = 1000
MAX_SECONDS = 60.0
"""Extraction stops at either, and the text says how far it got. Checked between pages."""

MIN_PAGE_CHARS = 25
"""Fewer visible characters than this and a page counts as having no text layer."""

SCANNED_MAX_PAGES = 20
SCANNED_MAX_BYTES = 5 * 1024 * 1024
"""A PDF with no text layer can only be read as an image, at full cost on every request, so it is
attached only when it is at most this large."""


@dataclass(frozen=True)
class PdfText:
    """What extraction got out of one PDF."""

    pages: list[str]
    """Text per page read, in order."""

    total_pages: int
    title: str = ""

    @property
    def empty_pages(self) -> list[int]:
        """1-based numbers of the pages read that have no usable text."""
        return [n for n, text in enumerate(self.pages, 1) if len("".join(text.split())) < MIN_PAGE_CHARS]

    @property
    def is_scanned(self) -> bool:
        return len(self.empty_pages) >= 0.9 * len(self.pages)

    def render(self, source: str) -> str:
        """The document as one text, with a header a worker can navigate it by."""
        notes = [f"Text extracted from the PDF {source}"]
        if self.title:
            notes.append(f"Title: {self.title}")
        read = f"{self.total_pages} pages"
        if len(self.pages) < self.total_pages:
            read += f", of which only the first {len(self.pages)} were extracted"
        notes.append(f"{read}. Each starts with a line '=== Page N ==='.")
        notes.append("Figures are not included, only text inside them. Table columns are aligned with spaces.")
        if self.empty_pages:
            shown = ", ".join(map(str, self.empty_pages[:20])) + (", ..." if len(self.empty_pages) > 20 else "")
            notes.append(f"No text could be extracted from page(s): {shown}.")
        body = "\n\n".join(f"=== Page {n} ===\n{text}" for n, text in enumerate(self.pages, 1))
        return "\n".join(notes) + "\n\n" + body


def is_pdf(item: object) -> bool:
    """Whether a tool result item is a PDF, by content too: servers often send a generic type."""
    return isinstance(item, BinaryContent) and (
        item.media_type == "application/pdf" or item.data[:1024].lstrip().startswith(b"%PDF-")
    )


def extract(data: bytes) -> PdfText:
    """Extract text page by page. Raises whatever `pdfplumber` does if the file can't be opened."""
    import pdfplumber

    # pdfminer warns about every malformed font and colour, straight into the chat.
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    deadline = time.monotonic() + MAX_SECONDS
    pages: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as document:
        total = len(document.pages)
        title = document.metadata.get("Title") if document.metadata else None
        for page in document.pages[:MAX_PAGES]:
            if pages and time.monotonic() > deadline:
                break
            try:
                text = page.extract_text(layout=True)
            except Exception:  # noqa: BLE001 — one bad page must not lose the document; it is listed as empty
                text = ""
            pages.append(_tidy(text))
            page.close()
    return PdfText(pages=pages, total_pages=total, title=" ".join(title.split()) if isinstance(title, str) else "")


def _tidy(text: str) -> str:
    """Drop the page margins and blank lines layout mode pads with, keeping column alignment."""
    return textwrap.dedent("\n".join(line.rstrip() for line in text.splitlines() if line.strip()))


@dataclass
class PdfToText(AbstractCapability[Any]):
    """Replaces every PDF a tool returns with its text.

    Runs inside `ToolGuardrail`, so secrets are redacted from the extracted text, and before
    `ToolOutputLimits`, so that long text is stored rather than kept in the history. A PDF that
    can't be used raises `ModelRetry`, which also keeps `verify.py` from counting it as read.

    One instance serves every worker in a run, so a document two of them fetch is extracted once.
    """

    _extracted: dict[str, PdfText] = field(default_factory=dict, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost", wrapped_by=[ToolGuardrail])

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        url = args.get("url")
        source = url if isinstance(url, str) else f"returned by {call.tool_name}"
        if isinstance(result, ToolReturn):
            return replace(
                result,
                return_value=await self._convert(result.return_value, source),
                content=await self._convert(result.content, source),
            )
        return await self._convert(result, source)

    async def _convert(self, value: Any, source: str) -> Any:
        if isinstance(value, list | tuple):
            return [await self._convert(item, source) for item in value] if any(map(is_pdf, value)) else value
        return await self._to_text(value, source) if is_pdf(value) else value

    async def _to_text(self, pdf: BinaryContent, source: str) -> str | BinaryContent:
        key = hashlib.sha256(pdf.data).hexdigest()
        # One at a time: extraction is CPU-bound Python, so running several gains nothing.
        async with self._lock:
            if key not in self._extracted:
                try:
                    self._extracted[key] = await asyncio.to_thread(extract, pdf.data)
                except Exception as exc:
                    raise ModelRetry(
                        f"The PDF {source} could not be read ({type(exc).__name__}). Use another source."
                    ) from exc
        text = self._extracted[key]
        if not text.is_scanned:
            return text.render(source)
        if text.total_pages <= SCANNED_MAX_PAGES and len(pdf.data) <= SCANNED_MAX_BYTES:
            return pdf
        raise ModelRetry(
            f"The PDF {source} is a scan without a text layer ({text.total_pages} pages), too large to read "
            "as images. Look for a text version or another source."
        )
