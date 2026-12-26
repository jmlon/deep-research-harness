"""Answers nobody sourced, questions asked twice, and saying which limit was hit.

All three come from one real run. Two of six workers cited manuals they never opened, and the wrong
answer that produced became the report's headline figure. The critic, not told which questions were
already waiting, asked for five of them again in other words. And everything skipped was labelled
"budget exhausted", when most of it was the breadth limit.
"""



from __future__ import annotations

from pathlib import Path

import pytest
from conftest import (
    BriefFactory,
    PipelineRunner,
    critic_model,
    failing_worker_model,
    gap_check_model,
    worker_model,
)
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage
from rich.console import Console

from deep_research import cli
from deep_research.agents import render_critique_prompt, render_gap_check_prompt
from deep_research.config import ModelPrice
from deep_research.models import ResearchReport, ResearchState, SubFinding
from deep_research.research import RunBudget, is_rewording, unresolved_by_priority

URL = "https://example.com/manual"

ANSWERED = [
    "How does a basic 68000 read or write bus cycle work, mechanically: which signals are involved (A1–A23, UDS/LDS, AS, R/W, DTACK), how do word vs. byte accesses use the data strobes, and what is the S0–S7 clock-state structure of a cycle?",
    "How long does a standard (zero-wait-state) bus cycle take in clock cycles and ns, and how does this differ between reads and writes at common speed grades (8, 10, 12.5, 16.67 MHz)?",
    "What are the critical datasheet timing parameters for interfacing memory: address-valid-to-AS, address setup/hold around AS, read data setup/hold relative to the clock edge, write data valid timing, and the DTACK setup requirement — with concrete values per speed grade?",
    "How does DTACK govern cycle termination: when must it be asserted to avoid wait states, what happens if it is late, and what are the rules/constraints for generating it (including the risk of asserting it too early and how designers commonly implement DTACK generation)?",
    "How do you calculate the allowable memory access time at a given clock speed — i.e., the time budget from address valid (or AS) until read data must be valid — and a worked example at a common clock rate?",
    "What special bus cycles and exceptions affect memory-subsystem design: read-modify-write (TAS) cycles, bus error (BERR) and retry behavior, and bus arbitration (BR/BG/BGACK) — including how the 68000 keeps the bus in a static state during bus grant?",
    "What additional timing considerations arise for DRAM-based designs (refresh interference, RAS/CAS interplay with the 68000 cycle, wait states for refresh) versus simple SRAM/ROM designs?",
    "What are the concrete per-speed-grade (8/10/12.5/16.67 MHz) MC68000 datasheet AC parameters relevant to interfacing memory: clock-to-address-valid and clock-to-AS delays, address setup/hold around AS, read-data setup/hold relative to the clock edge, write-data valid timing, and the DTACK setup requirement relative to the S4-end sampling edge?",
]

WAITING = [
    "How must DTACK be generated for a memory subsystem: what is the required DTACK setup/assertion width, what happens if it arrives late (wait states) or too early (risk of premature cycle termination), and what are the common circuit implementations (address-decode one-shots, counters, cascaded flip-flops)?",
    "Using the retrieved AC parameters, what is the exact allowable memory-access-time budget (from address valid / AS to read-data-valid) and a complete worked example at a common clock rate (e.g., 8 or 10 MHz) including margin subtraction and wait-state counts?",
    "How do TAS read-modify-write cycles, BERR and retry behavior, and bus arbitration (BR/BG/BGACK, including keeping the bus static during bus grant) constrain memory-subsystem design?",
    "What additional timing constraints do DRAM-based designs impose on the 68000 cycle (refresh interference, RAS/CAS timing interplay, wait states during refresh) versus simple SRAM/ROM designs?",
    "How does the MC68000 behave on a word (16-bit) transfer to an odd address — is it split into two byte cycles, does internal A0=1 yield a single LDS-only transfer, does the system depend on BERR to fault it, or is it simply undefined/unsupported per the user's manual and Motorola application notes?",
    "Per the M68000 User's Manual and Motorola application notes on memory interfacing, which bus signal do reference designs use to gate memory access/decode and to start the DTACK-generation path — AS, UDS/LDS, or address lines directly — and what does the manual recommend?",
]

REWORDED = {7: 2, 8: 3, 9: 4, 10: 5, 11: 6}
"""Index of each question the critic asked again -> the original it repeats."""

QUESTIONS = ANSWERED + WAITING


def finding(*, sourced: bool = True) -> SubFinding:
    source = {"kind": "web", "identifier": URL, "title": "T", "quoted_snippet": "s"}
    return SubFinding(
        subquestion="q",
        answer="an answer",
        confidence="high" if sourced else "low",
        sources=[source] if sourced else [],
        contradictions=[] if sourced else [f"Dropped unverified source(s) not confirmed retrieved this run: {URL}"],
    )


# --- answers without a source -----------------------------------------------------------

def citing_worker(*, fetches_when_asked: bool, fails_when_asked: bool = False) -> FunctionModel:
    """Cites a page it never fetched; when challenged, fetches it, insists, or crashes."""
    calls: dict[str, list] = {"histories": []}

    def respond(messages, info):
        calls["histories"].append(list(messages))
        usage = RequestUsage(input_tokens=1000, output_tokens=0)
        challenged = any(
            isinstance(p, UserPromptPart) and "successfully retrieved" in str(p.content)
            for m in messages if isinstance(m, ModelRequest) for p in m.parts
        )
        if challenged and fails_when_asked:
            raise RuntimeError("provider down")
        fetched = any(isinstance(p, ToolReturnPart) and p.tool_name == "web_fetch" for m in messages for p in m.parts)
        if challenged and fetches_when_asked and not fetched:
            return ModelResponse(parts=[ToolCallPart("web_fetch", {"url": URL})], usage=usage)
        answer = {
            "subquestion": "q",
            "answer": "303 ns" if fetched else "365 ns",
            "confidence": "high",
            "sources": [{"kind": "web", "identifier": URL, "title": "T", "quoted_snippet": "s"}],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)], usage=usage)

    model = FunctionModel(respond)
    model.calls = calls  # type: ignore[attr-defined]
    return model


@pytest.fixture
def offline_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer `web_fetch` without a network call."""
    from pydantic_ai.common_tools import web_fetch

    async def fake(self, url: str):
        return {"url": url, "title": "T", "content": "the page"}

    monkeypatch.setattr(web_fetch.WebFetchLocalTool, "__call__", fake)


def test_a_worker_that_fetched_nothing_is_asked_to_and_can_correct_itself(
    brief: BriefFactory, run_pipeline: PipelineRunner, offline_fetch: None
) -> None:
    model = citing_worker(fetches_when_asked=True)
    state, report, _ = run_pipeline(brief(subquestions=["a"]), worker=model)

    assert state.findings["a"].answer == "303 ns"
    assert [s.identifier for s in state.findings["a"].sources] == [URL]
    assert report.unresolved == []
    assert len(model.calls["histories"]) == 3, "one answer, one fetch, one corrected answer"
    assert model.calls["histories"][1][0] is not None and len(model.calls["histories"][1]) > 1, "same conversation"


@pytest.mark.parametrize("crashes", [False, True])
def test_an_answer_still_unsourced_is_kept_but_reported_as_unconfirmed(
    brief: BriefFactory, run_pipeline: PipelineRunner, crashes: bool
) -> None:
    model = citing_worker(fetches_when_asked=False, fails_when_asked=crashes)
    state, report, _ = run_pipeline(brief(subquestions=["a"]), worker=model)

    assert len(model.calls["histories"]) == 2, "it is asked once, not repeatedly"
    assert state.findings["a"].confidence == "low" and not state.findings["a"].sources
    assert [u for u in report.unresolved if "without a verified source" in u and u.endswith(": a")]


def test_running_out_of_budget_while_fetching_sources_keeps_the_answer(
    config, brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    budget = RunBudget.from_config(config)
    budget.usage.requests = config.budgets.request_limit - 1
    state, _, budget = run_pipeline(
        brief(subquestions=["a"]), worker=citing_worker(fetches_when_asked=True), budget=budget
    )
    assert state.findings["a"].answer == "365 ns"
    assert budget.exhausted_knob == "request_limit"


def test_asking_again_does_not_bill_the_first_answer_twice(
    config, brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    config.prices = {config.model.researcher: ModelPrice(input_usd_per_1m=1000, output_usd_per_1m=1000)}
    config.budgets.spend_limit_usd = 100
    _, _, budget = run_pipeline(brief(subquestions=["a"]), worker=citing_worker(fetches_when_asked=False))
    assert budget.spent_usd() == pytest.approx(2.0), "two calls of 1,000 tokens at $1 per 1,000"


# --- questions asked twice --------------------------------------------------------------

def test_the_real_rewordings_are_told_apart_from_the_real_new_questions() -> None:
    for later, question in enumerate(QUESTIONS):
        for earlier in range(later):
            expected = REWORDED.get(later) == earlier
            assert is_rewording(question, [QUESTIONS[earlier]]) is expected, (earlier, later)


def test_short_questions_are_never_called_rewordings() -> None:
    """Too few words to judge by: "follow-up-1" and "follow-up-2" share nearly all of theirs."""
    assert not is_rewording("follow-up-2", ["follow-up-1"])
    assert not is_rewording("What is DTACK?", ["What is DTACK for?"])


def test_a_retry_spends_its_slots_on_new_questions_first(brief: BriefFactory) -> None:
    state = ResearchState(
        brief=brief(subquestions=ANSWERED[:7], breadth_budget=10),
        findings={q: finding() for q in ANSWERED},
        unresolved_subquestions=list(WAITING),
    )
    new = [q for i, q in enumerate(WAITING, len(ANSWERED)) if i not in REWORDED]
    assert unresolved_by_priority(state)[: len(new)] == new
    assert sorted(unresolved_by_priority(state)) == sorted(WAITING), "a guess must never discard a question"

    cli._requeue_unresolved(state, Console(quiet=True))
    assert state.open_subquestions == new


def test_rewording_an_unsourced_answer_is_not_held_back(brief: BriefFactory) -> None:
    """Asking again is exactly right when the first answer had nothing behind it."""
    state = ResearchState(
        brief=brief(subquestions=[ANSWERED[4]]),
        findings={ANSWERED[4]: finding(sourced=False), ANSWERED[3]: finding()},
        unresolved_subquestions=[WAITING[0], WAITING[1]],
    )
    assert unresolved_by_priority(state) == [WAITING[1], WAITING[0]]


def test_the_gap_check_and_critic_see_what_is_already_waiting(brief: BriefFactory) -> None:
    state = ResearchState(brief=brief(), unresolved_subquestions=["already waiting"])
    report = ResearchReport(question="Q?", summary="s")
    assert "- already waiting" in render_gap_check_prompt(state)
    assert "- already waiting" in render_critique_prompt(state, report)


# --- why something was not researched ---------------------------------------------------

def line_for(report: ResearchReport, question: str) -> str:
    return next(u for u in report.unresolved if u.endswith(f": {question}"))


def test_the_breadth_limit_is_not_called_an_exhausted_budget(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    _, report, _ = run_pipeline(brief(subquestions=["a", "b"], breadth_budget=1))
    assert line_for(report, "b") == "Not researched (breadth limit of 1 sub-questions reached): b"


def test_the_depth_limit_is_named(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    _, report, _ = run_pipeline(
        brief(depth_budget=0), critic=critic_model(passed=False, issues=["i"], follow_ups=["more"])
    )
    assert "depth limit of 0" in line_for(report, "more")


def test_a_spent_budget_and_a_failed_worker_are_told_apart(
    config, brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    _, report, _ = run_pipeline(brief(subquestions=["a"]), worker=failing_worker_model(), gap=gap_check_model())
    assert "the worker failed" in line_for(report, "a")

    config.budgets.worker_concurrency = 1
    budget = RunBudget.from_config(config)
    budget.usage.requests = config.budgets.request_limit - 1
    _, report, _ = run_pipeline(brief(subquestions=["a", "b"]), worker=worker_model(), budget=budget)
    assert "budgets.request_limit" in line_for(report, "b")


def test_a_checkpoint_from_before_reasons_were_recorded_still_works(
    brief: BriefFactory, run_pipeline: PipelineRunner, tmp_path: Path
) -> None:
    state = ResearchState(brief=brief(subquestions=["a"]), open_subquestions=["a"], unresolved_subquestions=["old"])
    raw = state.model_dump()
    del raw["unresolved_reasons"]
    _, report, _ = run_pipeline(state.brief, state=ResearchState.model_validate(raw))
    assert line_for(report, "old") == "Not researched: old"


def test_a_reworded_question_is_marked_as_such_in_the_report(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    state = ResearchState(
        brief=brief(subquestions=[ANSWERED[3]]),
        findings={ANSWERED[3]: finding()},
        unresolved_subquestions=[WAITING[0], WAITING[4]],
    )
    _, report, _ = run_pipeline(state.brief, state=state)
    assert "similar to a question answered above" in line_for(report, WAITING[0])
    assert "similar" not in line_for(report, WAITING[4])
