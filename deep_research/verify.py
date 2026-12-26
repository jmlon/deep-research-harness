"""Deterministic, non-LLM verification (PRD §8, §10 item 1).

"A worker's SubFinding is only accepted if every source in it was actually fetched this run" —
this runs after every worker call, inspecting the run's own message history for tool calls that
actually returned content, no extra agent call and no extra cost. This is the "per-finding" half
of verification; the critic agent (agents.py/research.py) is the LLM-based "per-report" half.

Matching is deliberately by tool-call *shape* (a successful tool call with a `url` argument)
rather than by a specific tool name: the worker's `Researcher()` capability may resolve to a
provider-native web-fetch tool or the local DuckDuckGo/markdownify fallback depending on the
model, and both use `url` as the argument name, but native tool names vary by provider.

Which makes the base classes below load-bearing, because *which* shape you get depends on the
provider. `WebFetch` drops its local fallback whenever the model supports the provider-native
tool, and the two differ on exactly this: Anthropic models support a native `WebFetchTool`, so
fetches arrive as `NativeToolCallPart`/`NativeToolReturnPart`; OpenAI models don't, so `WebFetch`
falls back to the local markdownify tool and fetches arrive as `ToolCallPart`/`ToolReturnPart`.
Those are *siblings*, not subclasses. Matching either concrete class alone therefore works on one
provider and silently sees nothing on the other — and "no URL was fetched" is indistinguishable
here from "every citation is hallucinated", so every real source would be dropped from every
finding. Match `BaseToolCallPart`/`BaseToolReturnPart`, the common ancestors, so the check is
provider-agnostic; both expose the `args_as_dict()` and `outcome` used below.

Scope note: this checks URLs that were *fetched*. A URL that only ever appeared in a search
result the worker never opened is not accepted — reading the source is the bar (PRD §3:
"the source was actually fetched and read").

**MCP sources verify from the other end of the call** (PRD §5b, §10). A URL is evidence taken from
the tool call's *arguments* — the worker chose to fetch it. A Zotero item key generally never
appears in any argument: the worker asks for "attention interpretability" and the *server* decides
which keys come back. So MCP identifiers are matched against successful tool *returns*, attributed
to the server that produced them. Reading arguments alone — the natural extension of the web check
— would verify nothing at all about MCP sources while appearing to work.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic_ai.messages import BaseToolCallPart, BaseToolReturnPart, ModelMessage

from deep_research.models import ResearchReport, ResearchState, Source, SubFinding

MIN_MCP_IDENTIFIER_LENGTH = 4
"""Below this, a substring match against a tool return proves nothing.

MCP returns are matched by searching the serialized return text, because an identifier can arrive
as a JSON field (`{"key": "ABC12345"}`), inside a nested structure, or in a `text/plain` body with
no structure at all — and the harness deliberately knows nothing about any particular server's
schema. That works because real identifiers are long and distinctive (a Zotero key is 8
alphanumerics). A 1-3 character "identifier" would match almost any text by accident, so it is
rejected rather than accepted on weak evidence.
"""

_GENERIC_MCP_TOKENS = frozenset(
    {
        "true",
        "false",
        "null",
        "none",
        "item",
        "items",
        "text",
        "title",
        "data",
        "type",
        "name",
        "http",
        "https",
    }
)
"""Common JSON structural literals/keys that must never pass as retrieved MCP item IDs."""


_SPILL_READER_TOOLS = frozenset({"read_tool_result", "grep_tool_result"})
"""`ToolOutputLimits` tools that read back a tool return too large to keep in the message history."""


def _normalize_url(url: str) -> str:
    """Strip URL fragment and trailing path slash for tolerant exact-source comparison.

    Parentheses are compared percent-encoded, because that is how `Source.render_markdown` shows
    URLs to the synthesis model. A URL that can't be parsed is compared as plain text: it is
    model output, so it must fail to match rather than raise and take the run down.
    """
    url = url.replace("(", "%28").replace(")", "%29")
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    if parsed.scheme and parsed.netloc:
        path = parsed.path.rstrip("/") or "/"
        return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.query, ""))
    return url.rstrip("/")


def _source_key(source: Source) -> tuple[str, str | None, str]:
    """Canonical identity tuple for matching a cited source across verification steps."""
    identifier = _normalize_url(source.identifier) if source.kind == "web" else source.identifier
    server = None if source.kind == "web" else source.server
    return (source.kind, server, identifier)


def _is_error_content(content: Any) -> bool:
    """Whether a return carries a provider's error payload despite its `outcome`.

    Anthropic's native web fetch reports a page it couldn't load as a return with the default
    `outcome="success"` whose content is `{"type": "web_fetch_tool_result_error", "error_code": ...}`.
    """
    if not isinstance(content, Mapping):
        return False
    return bool(content.get("error_code")) or str(content.get("type", "")).endswith("_error")


def fetched_urls(
    messages: list[ModelMessage],
    *,
    exclude_tools: Collection[str] = (),
) -> set[str]:
    """URLs a successful web-fetch tool call actually fetched during this run's message history."""
    excluded = set(exclude_tools)
    returns_by_call_id = {
        part.tool_call_id: part
        for message in messages
        for part in getattr(message, "parts", [])
        if isinstance(part, BaseToolReturnPart)
    }

    urls: set[str] = set()
    for message in messages:
        for part in getattr(message, "parts", []):
            if not isinstance(part, BaseToolCallPart):
                continue
            if excluded and part.tool_name in excluded:
                continue
            args = part.args_as_dict() if part.args else {}
            url = args.get("url")
            if not isinstance(url, str):
                continue
            tool_return = returns_by_call_id.get(part.tool_call_id)
            if (
                tool_return is not None
                and tool_return.outcome == "success"
                and not _is_error_content(tool_return.content)
            ):
                urls.add(url)
    return urls


def _return_text(content: Any) -> str:
    """Serialize a tool return for substring searching, whatever shape it arrived in."""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, default=str)
    except (TypeError, ValueError):
        return str(content)


def mcp_evidence(messages: list[ModelMessage], tool_to_server: Mapping[str, str]) -> dict[str, str]:
    """Per-server text of everything its tools successfully returned this run.

    `tool_to_server` maps a tool name to the server that provides it, built at startup from each
    server's advertised tool list (see `mcp.py`). A tool the harness doesn't recognize contributes
    no evidence — notably `Researcher()`'s own web tools, which are verified by URL instead.

    The exception is reading back a spilled return. A large return is stored under a handle and
    only a preview stays in history, so an item ID may reach the model solely through
    `read_tool_result`/`grep_tool_result`. Those count for the server whose return announced the
    handle. Their first line is a header that echoes the model's own arguments, so it is dropped:
    otherwise grepping for an invented ID would verify it.
    """
    if not tool_to_server:
        return {}

    server_by_call_id: dict[str, str] = {}
    handle_by_call_id: dict[str, str] = {}
    for message in messages:
        for part in getattr(message, "parts", []):
            if not isinstance(part, BaseToolCallPart):
                continue
            if part.tool_name in tool_to_server:
                server_by_call_id[part.tool_call_id] = tool_to_server[part.tool_name]
            elif part.tool_name in _SPILL_READER_TOOLS:
                handle = (part.args_as_dict() if part.args else {}).get("handle")
                if isinstance(handle, str) and handle:
                    handle_by_call_id[part.tool_call_id] = handle

    evidence: dict[str, list[str]] = {}
    spill_reads: list[tuple[str, str]] = []
    for message in messages:
        for part in getattr(message, "parts", []):
            if not isinstance(part, BaseToolReturnPart) or part.outcome != "success":
                continue
            server = server_by_call_id.get(part.tool_call_id)
            if server is not None:
                evidence.setdefault(server, []).append(_return_text(part.content))
            elif part.tool_call_id in handle_by_call_id:
                _header, _, body = _return_text(part.content).partition("\n")
                spill_reads.append((handle_by_call_id[part.tool_call_id], body))

    for handle, body in spill_reads:
        marker = f"stored to handle {handle!r}"
        for chunks in evidence.values():
            if any(marker in chunk for chunk in chunks):
                chunks.append(body)
                break
    return {server: "\n".join(chunks) for server, chunks in evidence.items()}


def source_retrieved(source: Source, fetched: set[str], evidence: Mapping[str, str]) -> bool:
    """Whether this run actually retrieved what `source` claims to cite.

    Polymorphic in `source.kind`, per PRD §10 — the two kinds carry different evidence:

    - `web`: the URL (allowing fragment/trailing-slash normalization) was fetched successfully.
    - `mcp`: the identifier appears on token boundaries in what that server successfully returned.
      Well-formedness and generic JSON literals are not evidence.
    """
    if source.kind == "web":
        if source.identifier in fetched:
            return True
        normalized_fetched = {_normalize_url(u) for u in fetched}
        return _normalize_url(source.identifier) in normalized_fetched

    if (
        source.server is None
        or len(source.identifier) < MIN_MCP_IDENTIFIER_LENGTH
        or source.identifier.lower() in _GENERIC_MCP_TOKENS
    ):
        return False
    text = evidence.get(source.server, "")
    if not text:
        return False
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(source.identifier)}(?![A-Za-z0-9_])"
    return re.search(pattern, text) is not None


_DROPPED_NOTE = "Dropped unverified source(s) not confirmed retrieved this run: "


def lost_all_sources(finding: SubFinding) -> bool:
    """Whether `verify_finding` dropped every source this finding claimed, leaving it unsupported."""
    return not finding.sources and any(note.startswith(_DROPPED_NOTE) for note in finding.contradictions)


def verify_finding(
    finding: SubFinding,
    fetched: set[str],
    evidence: Mapping[str, str] | None = None,
) -> SubFinding:
    """Drop any cited source this run didn't actually retrieve.

    Closes the "agent cites a source it never really read" failure mode (PRD §8), for both source
    kinds. Dropped sources are noted in `contradictions` rather than silently disappearing, so a
    human reviewing the final report can still see that something was claimed but not
    substantiated. If every claimed source was dropped, confidence is downgraded to `"low"`.

    `evidence` defaults to empty, which means *no* MCP citation verifies. That is the correct
    default rather than an inconvenient one: an empty map means no recognized MCP tool returned
    anything this run, so a finding citing library items didn't get them from here.
    """
    evidence = evidence or {}
    dropped = [s for s in finding.sources if not source_retrieved(s, fetched, evidence)]
    if not dropped:
        return finding

    kept = [s for s in finding.sources if source_retrieved(s, fetched, evidence)]
    note = _DROPPED_NOTE + ", ".join(s.label() for s in dropped)
    updates: dict[str, Any] = {"sources": kept, "contradictions": [*finding.contradictions, note]}
    if not kept:
        updates["confidence"] = "low"
    return finding.model_copy(update=updates)


_CODE_OR_LINK = re.compile(
    r"""
    (?P<code>```.*?```|~~~.*?~~~|`[^`\n]+`)
    | (?P<image>!?)\[(?P<text>(?:\\.|[^\[\]\\]|\[(?:\\.|[^\[\]\\])*\])*)\]
      \(\s*<?(?P<target>[^\s()<>]*(?:\([^\s()<>]*\)[^\s()<>]*)*)>?
      (?:\s+(?:"[^"]*"|'[^']*'))?\s*\)
    | <(?P<auto>https?://[^\s<>]+)>
    | (?P<bare>https?://[^\s<>\[\]"'`|]+)
    """,
    re.VERBOSE | re.DOTALL | re.IGNORECASE,
)
"""Code (left alone), then the three ways Markdown makes a link: inline, `<autolink>`, bare URL."""


def _split_bare_url(raw: str) -> tuple[str, str]:
    """Split sentence punctuation, and an unbalanced closing parenthesis, off a bare URL."""
    url = raw
    while url and (url[-1] in ".,;:!?*_" or (url[-1] == ")" and url.count(")") > url.count("("))):
        url = url[:-1]
    return url, raw[len(url) :]


def _strip_unverified_links(text: str, allowed: Collection[str]) -> tuple[str, list[str]]:
    """Remove links in report prose whose target isn't in `allowed` (normalized URLs).

    The prose itself is kept: a link becomes its text, and a bare URL becomes inline code, so
    neither can pass for a citation. Same-page `#anchor` links are not citations and stay.
    Returns `(text, removed_targets)`.
    """
    removed: list[str] = []

    def replace(match: re.Match[str]) -> str:
        if match["code"] is not None:
            return match[0]
        if match["target"] is not None:
            label = _CODE_OR_LINK.sub(replace, match["text"])
            target = match["target"]
            if target.startswith("#") or _normalize_url(target) in allowed:
                start, end = match.span("text")
                offset = match.start()
                return match[0][: start - offset] + label + match[0][end - offset :]
            removed.append(target)
            return label
        url, trailing = (match["auto"], "") if match["auto"] is not None else _split_bare_url(match["bare"])
        if _normalize_url(url) in allowed:
            return match[0]
        removed.append(url)
        return f"`{url}`{trailing}"

    return _CODE_OR_LINK.sub(replace, text), removed


def verify_report(report: ResearchReport, state: ResearchState) -> tuple[ResearchReport, list[str]]:
    """Drop any report citation that is not present in the verified `state.findings`.

    Covers both places the synthesis model can cite: each section's `sources`, and links written
    inline in the summary and section bodies.

    Returns `(report, dropped_notes)`. If nothing was dropped, returns `(report, [])` untouched.
    """
    allowed = {
        _source_key(source)
        for finding in state.findings.values()
        for source in finding.sources
    }

    allowed_urls = {identifier for kind, _server, identifier in allowed if kind == "web"}

    dropped: list[Source] = []
    updated_sections = []
    summary, removed_links = _strip_unverified_links(report.summary, allowed_urls)
    for section in report.sections:
        kept = [s for s in section.sources if _source_key(s) in allowed]
        section_dropped = [s for s in section.sources if _source_key(s) not in allowed]
        content, section_links = _strip_unverified_links(section.content, allowed_urls)
        dropped.extend(section_dropped)
        removed_links.extend(section_links)
        updated_sections.append(section.model_copy(update={"sources": kept, "content": content}))

    notes: list[str] = []
    if dropped:
        notes.append(
            "Dropped unverified report citation(s) not present in findings: "
            + ", ".join(s.label() for s in dropped)
        )
    if removed_links:
        notes.append(
            "Removed unverified inline link(s) not present in findings: "
            + ", ".join(f"`{link}`" for link in dict.fromkeys(removed_links))
        )
    if not notes:
        return report, []
    return report.model_copy(update={"summary": summary, "sections": updated_sections}), notes
