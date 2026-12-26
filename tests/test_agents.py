"""Agent construction (PRD §5) — the retry budgets the worker is built with.

Pydantic AI defaults every retry budget to 1, and real runs died on each half of it: a worker
was killed by two consecutive paywalled `web_fetch` 403s, and another by a single malformed
SubFinding. `WORKER_RETRIES` is the fix; these tests pin it to the constructed agent so a
refactor of `build_worker_agent` can't silently drop it back to the library default.

Asserts against the agent's private `_max_*` fields because Pydantic AI exposes no public
accessor for the resolved budgets; if these break on an upgrade, re-check how `retries=` is
normalized rather than deleting the assertion.
"""

from __future__ import annotations

from pydantic_ai_harness.guardrails import ToolCallInfo

from deep_research.agents import (
    STRUCTURED_OUTPUT_RETRIES,
    WORKER_RETRIES,
    _findings_summary,
    _make_web_fetch_guard,
    build_critic_agent,
    build_gap_check_agent,
    build_lead_agent,
    build_synthesis_agent,
    build_worker_agent,
)
from deep_research.config import load_config
from deep_research.models import ResearchBrief, ResearchState, Source, SubFinding


def test_worker_tools_get_more_than_one_retry() -> None:
    """A 403 on `web_fetch` is routine web reality, not grounds to abandon a sub-question."""
    agent = build_worker_agent(load_config())
    assert agent._max_tool_retries == WORKER_RETRIES["tools"] > 1


def test_worker_output_validation_gets_a_second_attempt() -> None:
    """One malformed SubFinding from a weak model shouldn't kill the whole worker."""
    agent = build_worker_agent(load_config())
    assert agent._max_output_retries == WORKER_RETRIES["output"] > 1


def test_structured_output_agents_get_output_retries() -> None:
    """All four non-worker agents should retry malformed structured output beyond default 1."""
    cfg = load_config()
    for builder in (build_lead_agent, build_gap_check_agent, build_synthesis_agent, build_critic_agent):
        agent = builder(cfg)
        assert agent._max_output_retries == STRUCTURED_OUTPUT_RETRIES["output"] > 1


def test_worker_has_no_nested_subagents_delegation() -> None:
    """Nested Researcher delegation hides fetches from verify.py and drops MCP toolsets."""
    from pydantic_ai.capabilities import CompactionThreshold
    from pydantic_ai_harness.compaction import WarnNearLimits
    from pydantic_ai_harness.detect_loops import DetectLoops
    from pydantic_ai_harness.guardrails import ToolGuardrail
    from pydantic_ai_harness.sub_agents import SubAgents
    from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
    from pydantic_ai_harness.warn_on_cache_busts import WarnOnCacheBusts
    from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits

    agent = build_worker_agent(load_config())

    def _walk(cap: object) -> list[object]:
        found = [cap]
        for child in getattr(cap, "capabilities", ()):
            found.extend(_walk(child))
        return found

    all_caps = _walk(agent._root_capability)
    assert not any(isinstance(c, SubAgents) for c in all_caps)
    for expected in (
        ToolOutputLimits,
        ToolGuardrail,
        CompactionThreshold,
        WarnNearLimits,
        WrapUpAtLimits,
        DetectLoops,
        WarnOnCacheBusts,
    ):
        assert any(isinstance(c, expected) for c in all_caps), f"missing {expected.__name__}"


def test_findings_summary_includes_verified_sources() -> None:
    """Synthesis and critic prompts must see finding.sources to cite and cross-check them."""
    brief = ResearchBrief(question="Q?", subquestions=["s1"], depth_budget=1, breadth_budget=2)
    state = ResearchState(
        brief=brief,
        findings={
            "s1": SubFinding(
                subquestion="s1",
                answer="Answer text",
                confidence="high",
                sources=[
                    Source(kind="web", identifier="https://example.com/a", title="Example A", quoted_snippet="qA"),
                    Source(kind="mcp", server="zotero", identifier="ABC12345", title="Paper B", quoted_snippet="qB"),
                ],
            )
        },
    )
    summary = _findings_summary(state)
    assert "https://example.com/a" in summary
    assert "zotero item `ABC12345`" in summary


def test_web_fetch_guard_blocks_internal_hosts_and_exfil_queries() -> None:
    guard = _make_web_fetch_guard(mcp_tool_names={"search_items"}, has_mcp=True)

    assert guard(ToolCallInfo(name="web_fetch", args={"url": "https://example.com/doc"}, tool_call_id="1")).action == "allow"
    assert guard(ToolCallInfo(name="search_items", args={"url": "http://127.0.0.1/local"}, tool_call_id="2")).action == "allow"
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "http://127.0.0.1/secret"}, tool_call_id="3")).action == "block"
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "http://169.254.169.254/latest/meta-data"}, tool_call_id="4")).action == "block"
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "http://localhost:8080/admin"}, tool_call_id="5")).action == "block"
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "file:///etc/passwd"}, tool_call_id="6")).action == "block"
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "https://evil.example/?d=" + "x" * 3000}, tool_call_id="7")).action == "block"


def test_web_fetch_guard_blocks_a_malformed_url_instead_of_raising() -> None:
    from pydantic_ai_harness.guardrails import ToolCallInfo

    guard = _make_web_fetch_guard(mcp_tool_names=(), has_mcp=False)
    assert guard(ToolCallInfo(name="web_fetch", args={"url": "http://[bad"}, tool_call_id="1")).action == "block"


def _searching_worker(max_requests: int, *, obeys: bool = True):
    """Run a worker whose model always wants another search. Returns `(result or error, tool choices)`."""
    import asyncio

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.settings import ToolOrOutput
    from pydantic_ai.toolsets import FunctionToolset

    config = load_config()
    config.budgets.worker_request_limit = max_requests
    toolset = FunctionToolset()

    @toolset.tool_plain
    def search_items(query: str) -> str:
        return f"results for {query}"

    seen: list[object] = []

    def respond(messages, info):
        choice = (info.model_settings or {}).get("tool_choice")
        seen.append(choice)
        if obeys and choice == ToolOrOutput(function_tools=[]):
            answer = {"subquestion": "q", "answer": "partial", "confidence": "low", "sources": []}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])
        return ModelResponse(parts=[ToolCallPart("search_items", {"query": f"q{len(seen)}"})])

    agent = build_worker_agent(config, [toolset], mcp_tool_names=["search_items"])

    async def go():
        with agent.override(model=FunctionModel(respond)):
            return await agent.run("go")

    try:
        return asyncio.run(go()), seen
    except Exception as exc:  # noqa: BLE001 — the caller asserts on it
        return exc, seen


def test_a_worker_at_its_request_cap_answers_with_what_it_has() -> None:
    """Workers share one request pool; one that keeps searching could drain it for all."""
    result, seen = _searching_worker(5)
    assert result.output.answer == "partial", "work already paid for must not be thrown away"
    assert len(seen) == 5


def test_a_worker_that_ignores_the_cap_is_stopped() -> None:
    from deep_research.agents import WorkerRequestLimitExceeded

    error, seen = _searching_worker(5, obeys=False)
    assert isinstance(error, WorkerRequestLimitExceeded)
    assert len(seen) <= 5 + 2
