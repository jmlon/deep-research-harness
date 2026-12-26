"""PDFs reach the worker as text it can search, never as an attachment it pays for on every request.

A real run over two ~190-page manuals spent 2.9M tokens in 18 requests because each fetched PDF was
attached whole and re-sent every turn.
"""

from __future__ import annotations

import asyncio
import re

import pytest
from pydantic_ai.messages import BinaryContent, ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from deep_research import pdf
from deep_research.agents import build_worker_agent
from deep_research.config import load_config
from deep_research.verify import fetched_urls

URL = "https://example.com/manual.pdf"


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF. Each page is raw content-stream operators run at 10pt Courier."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ]
    for i, operators in enumerate(pages):
        stream = f"BT /F1 10 Tf 40 700 Td 14 TL {operators} ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    return (out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").encode()


def prose(text: str) -> str:
    return " ".join(f"({line}) Tj T*" for line in text.splitlines())


def as_content(data: bytes, media_type: str = "application/pdf") -> BinaryContent:
    return BinaryContent(data=data, media_type=media_type)


def run_worker(document: object, *steps, fetches: int = 1):
    """Run a real worker that fetches `document`, then takes `steps`. Returns `(messages, requests)`.

    Each step is given the text of the previous tool result and returns `(tool_name, args)`.
    """
    toolset = FunctionToolset()

    @toolset.tool_plain
    def get_document(url: str):
        return document

    sent: list[list[object]] = []

    def respond(messages, info):
        sent.append([p for m in messages for p in m.parts])
        turn = len(sent) - 1
        if turn < fetches:
            return ModelResponse(parts=[ToolCallPart("get_document", {"url": URL})])
        if turn - fetches < len(steps):
            name, args = steps[turn - fetches](str(getattr(messages[-1].parts[0], "content", "")))
            return ModelResponse(parts=[ToolCallPart(name, args)])
        answer = {"subquestion": "q", "answer": "a", "confidence": "low", "sources": []}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    agent = build_worker_agent(load_config(), [toolset])

    async def go():
        with agent.override(model=FunctionModel(respond)):
            return await agent.run("go")

    return asyncio.run(go()).all_messages(), sent


def attachments(parts: list[object]) -> list[object]:
    return [f for p in parts for f in (getattr(p, "files", None) or [])]


def test_cells_separated_only_by_kerning_stay_separate() -> None:
    """The real failure: a timing row whose columns are offsets in a TJ array read as `360350`."""
    row = "[(Clock High to AS) -4000 (3) -3000 (60) -3000 (3) -3000 (50) -3000 (ns)] TJ"
    text = pdf.extract(make_pdf([row])).pages[0]
    assert re.search(r"AS\s+3\s+60\s+3\s+50\s+ns", text), text


def test_a_long_pdf_is_stored_and_searched_not_attached() -> None:
    filler = "\n".join(f"filler line {i} of ordinary manual prose here" for i in range(45))
    pages = [prose(filler)] * 11 + [prose("The DTACK setup time is 20 ns at 8 MHz")]

    def search(preview: str):
        handle = re.search(r"handle '([^']+)'", preview)
        assert handle, f"a long PDF should have been stored, got: {preview[:300]}"
        return "grep_tool_result", {"handle": handle[1], "pattern": "DTACK setup"}

    messages, sent = run_worker(as_content(make_pdf(pages)), search)

    assert not any(attachments(parts) for parts in sent)
    assert "20 ns at 8 MHz" in str(sent[-1][-1].content)
    assert sum(len(str(getattr(p, "content", ""))) for p in sent[-1]) < 10_000
    assert fetched_urls(messages) == {URL}, "converting the result must not cost the citation"


def test_a_short_pdf_is_given_as_text_with_its_page_numbers() -> None:
    document = as_content(make_pdf([prose("First page of the document text"), prose("Second page of the text")]))
    _, sent = run_worker(document)
    content = str(sent[-1][-1].content)
    assert URL in content and "2 pages" in content
    assert content.index("=== Page 2 ===") < content.index("Second page")


def test_a_pdf_sent_with_a_generic_type_is_still_recognised() -> None:
    document = as_content(make_pdf([prose("Some readable text on this page")]), "application/octet-stream")
    _, sent = run_worker(document)
    assert "Some readable text" in str(sent[-1][-1].content)


def test_other_binary_results_are_left_alone() -> None:
    _, sent = run_worker(as_content(b"\x89PNG\r\n\x1a\n", "image/png"))
    assert [f.media_type for f in attachments(sent[-1])] == ["image/png"]


def test_a_short_scan_is_attached() -> None:
    _, sent = run_worker(as_content(make_pdf([""] * 2)))
    assert [f.media_type for f in attachments(sent[-1])] == ["application/pdf"]


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (make_pdf([""] * (pdf.SCANNED_MAX_PAGES + 1)), "scan without a text layer"),
        (b"%PDF-1.4 truncated", "could not be read"),
    ],
)
def test_an_unusable_pdf_is_refused_and_cannot_be_cited(data: bytes, reason: str) -> None:
    messages, sent = run_worker(as_content(data))
    assert not attachments(sent[-1])
    assert reason in str(sent[-1][-1].content)
    assert fetched_urls(messages) == set(), "a document nobody could read is not a source"


def test_secrets_in_a_pdf_are_redacted_like_any_other_text() -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" + "k1L2m3N4o5P6q7R8"
    _, sent = run_worker(as_content(make_pdf([prose(f"The leaked token is {secret} in plain text")])))
    content = str(sent[-1][-1].content)
    assert "leaked token" in content and secret not in content


def test_the_same_document_is_extracted_once_per_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = pdf.extract
    monkeypatch.setattr(pdf, "extract", lambda data: calls.append(1) or real(data))
    run_worker(as_content(make_pdf([prose("Text worth reading exactly once")])), fetches=3)
    assert len(calls) == 1


def test_a_partial_extraction_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text that silently stops halfway reads as "the document doesn't cover this"."""
    monkeypatch.setattr(pdf, "MAX_PAGES", 2)
    text = pdf.extract(make_pdf([prose("A page with enough text to count")] * 3)).render(URL)
    assert "3 pages, of which only the first 2 were extracted" in text


def test_pages_without_text_are_listed() -> None:
    page = prose("A page with enough text to count")
    assert "No text could be extracted from page(s): 2." in pdf.extract(make_pdf([page, "", page])).render(URL)
