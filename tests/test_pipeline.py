"""The research pipeline, end to end and offline.

Most of these assert one property: **a report never claims more coverage than it has.** That
guarantee was absent for a long time - `open_subquestions` is a work queue, emptied as each
round completes, so by synthesis time nothing distinguished "covered everything" from "the
budget cut us off", and the report said the former either way.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from conftest import (
    BriefFactory,
    PipelineRunner,
    critic_model,
    failing_worker_model,
    gap_check_model,
    recording_synthesis_model,
    rejecting_critic_model,
    synthesis_model,
    worker_model,
    writing_critic_model,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage, UsageLimits

from deep_research.models import ResearchReport, ResearchState
from deep_research.research import MAX_REPORT_REVISIONS, RunBudget


def unresolved_mentioning(report: ResearchReport, needle: str) -> bool:
    return any(needle in item for item in report.unresolved)


# --- coverage honesty -------------------------------------------------------------------

def test_a_clean_run_reports_nothing_unresolved(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    state, report, _ = run_pipeline(brief(subquestions=["a", "b"]))
    assert len(state.findings) == 2
    assert report.unresolved == []
    assert state.unresolved_subquestions == []


def test_sub_questions_cut_by_the_breadth_budget_reach_the_report(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    state, report, _ = run_pipeline(brief(subquestions=[f"s{i}" for i in range(6)], breadth_budget=3))

    assert len(state.findings) == 3
    assert sorted(state.unresolved_subquestions) == ["s3", "s4", "s5"]
    for skipped in ("s3", "s4", "s5"):
        assert unresolved_mentioning(report, skipped), f"{skipped} was dropped without a trace"


def test_gap_check_follow_ups_that_do_not_fit_are_reported(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    state, _report, _ = run_pipeline(
        brief(subquestions=["a", "b"], breadth_budget=3, depth_budget=3),
        gap=gap_check_model(*[f"g{i}" for i in range(5)]),
    )
    # One follow-up fits in the remaining slot; the other four must be accounted for.
    assert len(state.findings) == 3
    assert len(state.unresolved_subquestions) == 4


def test_critic_follow_ups_that_cannot_be_afforded_are_reported(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """The critic named research that would fix its complaint and we couldn't run it.

    Reporting only the complaint, and not the specific research it asked for, loses the most
    actionable part of the critique.
    """
    _, report, _ = run_pipeline(
        brief(subquestions=["a", "b"], breadth_budget=2, depth_budget=2),
        critic=critic_model(passed=False, issues=["missing X"], follow_ups=["research-X"]),
    )
    assert unresolved_mentioning(report, "research-X")
    assert unresolved_mentioning(report, "missing X")


def test_report_unresolved_does_not_depend_on_the_synthesis_model_cooperating(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """Honesty is enforced in code, not requested in a prompt (the PRD's stance on the critic).

    The synthesis model here ignores its instructions and returns an empty `unresolved`.
    """
    _, report, _ = run_pipeline(
        brief(subquestions=[f"s{i}" for i in range(4)], breadth_budget=1),
        synthesis=synthesis_model(unresolved=[]),
    )
    assert len(report.unresolved) == 3


# --- worker failure handling ------------------------------------------------------------

def test_a_permanently_failing_worker_becomes_unresolved_not_an_empty_finding(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """An empty finding would occupy a breadth slot, block retry on resume, and pad the report."""
    state, report, _ = run_pipeline(brief(subquestions=["a", "b"]), worker=failing_worker_model())

    assert state.findings == {}
    assert sorted(state.unresolved_subquestions) == ["a", "b"]
    assert len(report.unresolved) == 2


def test_a_transient_worker_failure_is_retried_once_and_recovers(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    model = worker_model(fail_times=1)
    state, report, _ = run_pipeline(brief(subquestions=["a"]), worker=model)

    assert len(state.findings) == 1
    assert model.calls["n"] == 2, "PRD §8 asks for exactly one retry"
    assert report.unresolved == []


def test_a_sub_question_that_later_succeeds_stops_being_reported_as_a_gap(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """Otherwise a question answered on a later round appears as both a finding and a gap."""
    state = ResearchState(
        brief=brief(subquestions=["a"]), open_subquestions=["a"], unresolved_subquestions=["a"]
    )
    state, report, _ = run_pipeline(brief(subquestions=["a"]), state=state)

    assert "a" in state.findings
    assert state.unresolved_subquestions == []
    assert report.unresolved == []


# --- critic-driven report revision (writing problems, not research gaps) -----------------

def test_writing_issues_trigger_a_revision_with_the_critique_in_the_prompt(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """A real run shipped a 4KB draft ignoring most of its findings: the critic's issues were
    all writing problems, it proposed no follow-ups, and the loop's only remedy was more
    research. A rewrite pass must happen instead — and it must actually see the critique.
    """
    synthesis = recording_synthesis_model()
    critic = writing_critic_model(issues=["the draft omits the tools finding"], pass_on_attempt=2)
    state, report, _ = run_pipeline(brief(subquestions=["a"]), synthesis=synthesis, critic=critic)

    assert state.critic_passed is True
    assert len(synthesis.calls["prompts"]) == 2, "initial draft, then exactly one revision"
    assert "the draft omits the tools finding" in synthesis.calls["prompts"][1]
    assert "the draft omits the tools finding" not in synthesis.calls["prompts"][0]
    assert not unresolved_mentioning(report, "omits the tools finding"), (
        "an issue the revision fixed must not survive into the report"
    )


def test_revisions_are_bounded_and_a_still_failing_draft_ships_with_issues_noted(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """A synthesis model and a critic can genuinely disagree; ping-ponging drafts between them
    would burn the report allowance without converging.
    """
    synthesis = recording_synthesis_model()
    critic = writing_critic_model(issues=["never good enough"])
    state, report, _ = run_pipeline(brief(subquestions=["a"]), synthesis=synthesis, critic=critic)

    assert state.status == "done"
    assert len(synthesis.calls["prompts"]) == 1 + MAX_REPORT_REVISIONS
    assert critic.calls["n"] == 1 + MAX_REPORT_REVISIONS, "every revision is re-critiqued"
    assert state.critic_passed is False
    assert unresolved_mentioning(report, "never good enough"), (
        "an unfixed writing issue must survive into the report"
    )


# --- termination and budgets ------------------------------------------------------------

def test_a_critic_that_never_passes_still_terminates(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """PRD §10: "bounded by depth_budget so critique can't loop forever".

    Two bounds now compose: research rounds are capped by `depth_budget`, and once those are
    spent the loop gets `MAX_REPORT_REVISIONS` rewrite-only passes before shipping. Each pass
    of either kind ends in exactly one critique, plus the initial one.
    """
    critic = rejecting_critic_model()
    state, report, _ = run_pipeline(
        brief(subquestions=["a", "b"], depth_budget=2, breadth_budget=6), critic=critic
    )

    assert state.status == "done"
    assert critic.calls["n"] == 1 + 2 + MAX_REPORT_REVISIONS, (
        "one critique per write-up pass: the initial draft, one per depth_budget research "
        "round, one per rewrite-only revision"
    )
    assert report.unresolved, "an unsatisfied critic's issues must survive into the report"


def test_research_that_exhausts_its_budget_still_produces_a_report(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """The failure this prevents: pay for the research, then get nothing back.

    Reproduces a real run - the research ceiling was blown, and because the write-up was funded
    from a slice of that same ceiling, synthesis had nothing left and the run died with the
    findings gathered and no output.
    """
    starved = RunBudget(
        usage=RunUsage(),
        research_limits=UsageLimits(total_tokens_limit=60),  # blown by the first worker
        report_token_allowance=100_000,
        report_spend_allowance_usd=Decimal(1),
    )
    state, report, _ = run_pipeline(brief(subquestions=[f"s{i}" for i in range(4)]), budget=starved)

    assert report is not None
    assert state.findings == {}
    assert len(report.unresolved) >= 4, "a report built from nothing must say so"


def test_an_unusable_report_allowance_fails_loudly(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """With the write-up guaranteed its own budget, failing to write is a sizing problem.

    It should surface as such rather than being swallowed into an empty report.
    """
    no_allowance = RunBudget(
        usage=RunUsage(),
        research_limits=UsageLimits(total_tokens_limit=100_000),
        report_token_allowance=1,
        report_spend_allowance_usd=Decimal(1),
    )
    with pytest.raises(UsageLimitExceeded):
        run_pipeline(brief(subquestions=["a"]), budget=no_allowance)


def test_every_agent_call_bills_the_same_accumulator(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    """3 workers + gap check + synthesis + critique, on one budget rather than six."""
    _, _, budget = run_pipeline(brief(subquestions=["a", "b", "c"]))
    assert budget.usage.requests == 6


# --- checkpointing ----------------------------------------------------------------------

def test_progress_is_checkpointed_for_resume(brief: BriefFactory, run_pipeline: PipelineRunner, tmp_path: Path) -> None:
    state, _, _ = run_pipeline(brief(subquestions=["a", "b"]))
    reloaded = ResearchState.load(tmp_path / "state.json")

    assert reloaded.status == "done"
    assert set(reloaded.findings) == set(state.findings)
    assert reloaded.unresolved_subquestions == state.unresolved_subquestions


def test_synthesis_prompt_includes_verified_sources_and_strips_fake_report_citations(
    brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    from pydantic_ai.models.test import TestModel

    synthesis = TestModel(
        custom_output_args={
            "question": "Q?",
            "summary": "summary",
            "sections": [
                {
                    "heading": "H",
                    "content": "Body",
                    "sources": [
                        {
                            "kind": "web",
                            "identifier": "https://example.com/invented",
                            "title": "Fake",
                            "quoted_snippet": "nope",
                        }
                    ],
                }
            ],
            "unresolved": [],
            "assumptions": [],
        }
    )
    _, report, _ = run_pipeline(brief(subquestions=["a"]), synthesis=synthesis)
    assert report.sections[0].sources == []
    assert unresolved_mentioning(report, "https://example.com/invented")


def test_synthesis_receives_finding_sources_in_prompt(
    brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    from deep_research.models import Source, SubFinding

    seeded = ResearchState(
        brief=brief(subquestions=["a"]),
        findings={
            "a": SubFinding(
                subquestion="a",
                answer="verified answer",
                confidence="high",
                sources=[
                    Source(
                        kind="web",
                        identifier="https://example.com/real",
                        title="Real Page",
                        quoted_snippet="evidence",
                    )
                ],
            )
        },
        open_subquestions=[],
    )
    synthesis = recording_synthesis_model()
    state, _, _ = run_pipeline(brief(subquestions=["a"]), state=seeded, synthesis=synthesis)
    assert "https://example.com/real" in synthesis.calls["prompts"][0]
    assert "<untrusted_findings>" in synthesis.calls["prompts"][0]
    assert state.status == "done"


def test_tool_source_assumptions_are_merged_into_report(
    brief: BriefFactory, tmp_path: Path, config, console
) -> None:
    import asyncio

    from deep_research.agents import (
        build_critic_agent,
        build_gap_check_agent,
        build_synthesis_agent,
        build_worker_agent,
    )
    from deep_research.research import ToolSources, run_research_pipeline

    st = ResearchState(brief=brief(subquestions=["a"]), open_subquestions=["a"])
    w = build_worker_agent(config)
    g = build_gap_check_agent(config)
    s = build_synthesis_agent(config)
    c = build_critic_agent(config)
    sources = ToolSources(assumptions=("Optional MCP server 'zotero' was unavailable.",))
    with (
        w.override(model=worker_model()),
        g.override(model=gap_check_model()),
        s.override(model=synthesis_model()),
        c.override(model=critic_model()),
    ):
        report = asyncio.run(
            run_research_pipeline(
                w, g, s, c, st, tmp_path / "state.json", config, console, sources=sources
            )
        )
    assert "Optional MCP server 'zotero' was unavailable." in report.assumptions


def test_resuming_with_gap_checking_status_runs_gap_check(
    brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    """When `--depth-budget` is raised on a finished run, status becomes gap_checking."""
    from deep_research.models import SubFinding

    st = ResearchState(
        brief=brief(subquestions=["a"], breadth_budget=4, depth_budget=2),
        findings={"a": SubFinding(subquestion="a", answer="ans", confidence="high")},
        open_subquestions=[],
        round=1,
        status="gap_checking",
    )
    state, _, _ = run_pipeline(
        brief(subquestions=["a"], breadth_budget=4, depth_budget=2),
        state=st,
        gap=gap_check_model("follow-up-b"),
    )
    assert "follow-up-b" in state.findings
    assert state.round == 2


# --- provider failures after the research is paid for ------------------------------------

def test_a_failing_critic_ships_the_report_marked_unreviewed(
    brief: BriefFactory, run_pipeline: PipelineRunner, tmp_path: Path
) -> None:
    """A 503 from the critic used to fail the run and discard a finished report."""
    st, report, _ = run_pipeline(brief(), critic=failing_worker_model())

    assert report.summary == "summary"
    assert unresolved_mentioning(report, "not independently reviewed")
    assert st.status == "done" and st.critic_passed is False
    assert ResearchState.load(tmp_path / "state.json").report == report


def test_a_failing_gap_check_still_produces_a_report(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    st, report, _ = run_pipeline(brief(), gap=failing_worker_model())

    assert set(st.findings) == {"a", "b"}
    assert unresolved_mentioning(report, "gap check failed")


def test_a_failing_rewrite_keeps_the_previous_draft(brief: BriefFactory, run_pipeline: PipelineRunner) -> None:
    from pydantic_ai.models.function import FunctionModel

    first = recording_synthesis_model()

    def respond(messages, info):
        if first.calls["prompts"]:
            raise RuntimeError("HTTP 503")
        return first.function(messages, info)

    _, report, _ = run_pipeline(
        brief(), synthesis=FunctionModel(respond), critic=writing_critic_model(issues=["too thin"])
    )
    assert report.summary == "draft 1"
    assert "too thin" in report.unresolved


def test_a_malformed_source_url_in_the_report_does_not_fail_the_run(
    brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    from pydantic_ai.models.test import TestModel

    bad = {"kind": "web", "identifier": "http://[bad", "title": "T", "quoted_snippet": "s"}
    synthesis = TestModel(
        custom_output_args={
            "question": "Q?", "summary": "s", "unresolved": [], "assumptions": [],
            "sections": [{"heading": "H", "content": "c", "sources": [bad]}],
        }
    )
    _, report, _ = run_pipeline(brief(), synthesis=synthesis)
    assert report.sections[0].sources == []
    assert unresolved_mentioning(report, "http://[bad")


# --- checkpointing within a round ---------------------------------------------------------

def _interrupted_after_first_finding(state: ResearchState, state_path: Path, config, console) -> None:
    """Run one round where "a" fails, "b" succeeds and "c" hangs; interrupt it once "b" is saved."""
    import asyncio

    from pydantic_ai.models.function import FunctionModel

    from deep_research.agents import build_worker_agent
    from deep_research.research import research_round

    async def respond(messages, info):
        prompt = str(messages[0].parts[-1].content)
        if "research: a\n" in prompt:
            raise RuntimeError("HTTP 503")
        if "research: c\n" in prompt:
            await asyncio.Event().wait()
        return worker_model().function(messages, info)

    async def go() -> None:
        agent = build_worker_agent(config)
        with agent.override(model=FunctionModel(respond)):
            task = asyncio.create_task(
                research_round(
                    agent, ["a", "b", "c"], state, state_path, config, RunBudget.from_config(config), console
                )
            )
            async with asyncio.timeout(20):
                while not (state_path.exists() and ResearchState.load(state_path).findings):
                    await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(go())


def test_an_interrupted_round_keeps_the_findings_that_finished(
    brief: BriefFactory, run_pipeline: PipelineRunner, config, console, tmp_path: Path
) -> None:
    """Findings used to be saved only when the whole round ended, so a Ctrl-C lost all of them."""
    path = tmp_path / "interrupted.json"
    questions = ["a", "b", "c"]
    state = ResearchState(
        brief=brief(subquestions=questions), open_subquestions=questions, unresolved_subquestions=["b"]
    )
    _interrupted_after_first_finding(state, path, config, console)

    saved = ResearchState.load(path)
    assert list(saved.findings) == ["b"]
    assert saved.open_subquestions == ["a", "c"], "failed and unfinished work must both be retried"
    assert saved.unresolved_subquestions == [], "an answered question must not also be listed as a gap"

    worker = worker_model()
    resumed, _, _ = run_pipeline(saved.brief, state=saved, worker=worker)
    assert set(resumed.findings) == {"a", "b", "c"}
    assert worker.calls["n"] == 2, "the finished sub-question must not be researched again"


def test_findings_keep_the_order_they_were_asked_in(
    brief: BriefFactory, run_pipeline: PipelineRunner
) -> None:
    import asyncio

    from pydantic_ai.models.function import FunctionModel

    finished: list[str] = []

    async def respond(messages, info):
        first = "research: a\n" in str(messages[0].parts[-1].content)
        while first and not finished:
            await asyncio.sleep(0.01)
        finished.append("a" if first else "b")
        return worker_model().function(messages, info)

    st, _, _ = run_pipeline(brief(), worker=FunctionModel(respond))
    assert finished == ["b", "a"]
    assert list(st.findings) == ["a", "b"]


def test_a_failed_mid_round_checkpoint_does_not_stop_the_other_workers(
    brief: BriefFactory, run_pipeline: PipelineRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_save = ResearchState.save
    failures = {"n": 0}

    def flaky(self: ResearchState, path: Path) -> None:
        if len(self.findings) == 1 and not failures["n"]:
            failures["n"] += 1
            raise OSError("disk hiccup")
        real_save(self, path)

    monkeypatch.setattr(ResearchState, "save", flaky)
    st, _, _ = run_pipeline(brief())
    assert failures["n"] == 1
    assert set(st.findings) == {"a", "b"}


# --- running out of research budget mid-run -----------------------------------------------

def _run_with_requests_left(config, brief: BriefFactory, tmp_path: Path, left: int, *, worker, gap, questions):
    """Run the pipeline with `left` research requests remaining; returns (state, report, output)."""
    import asyncio
    import io

    from rich.console import Console

    from deep_research import agents
    from deep_research.research import run_research_pipeline

    budget = RunBudget.from_config(config)
    budget.usage.requests = config.budgets.request_limit - left
    state = ResearchState(brief=brief(subquestions=questions), open_subquestions=list(questions))
    w, g = agents.build_worker_agent(config), agents.build_gap_check_agent(config)
    s, c = agents.build_synthesis_agent(config), agents.build_critic_agent(config)
    out = io.StringIO()
    with (
        w.override(model=worker), g.override(model=gap),
        s.override(model=synthesis_model()), c.override(model=critic_model()),
    ):
        report = asyncio.run(
            run_research_pipeline(
                w, g, s, c, state, tmp_path / "s.json", config, Console(file=out, width=300), budget
            )
        )
    return state, report, budget, out.getvalue()


def test_running_out_mid_round_is_reported_once_and_names_the_setting(
    config, brief: BriefFactory, tmp_path: Path
) -> None:
    """A real run printed one "Budget reached" per question and never said which budget."""
    config.budgets.worker_concurrency = 1
    config.budgets.request_limit = 1000
    worker = worker_model()
    questions = ["a", "b", "c", "d"]
    state, report, budget, out = _run_with_requests_left(
        config, brief, tmp_path, 1, worker=worker, gap=failing_worker_model(), questions=questions
    )

    assert list(state.findings) == ["a"]
    assert out.count("Research budget reached") == 1
    assert "budgets.request_limit = 1,000" in out and "3 sub-question(s)" in out
    assert "Gap check failed" not in out, "a gap check can't lead anywhere once research is over"
    assert budget.exhausted_knob == "request_limit"
    assert all(unresolved_mentioning(report, f": {q}") for q in ["b", "c", "d"])


def test_a_gap_check_that_uses_the_last_request_does_not_start_a_barrage(
    config, brief: BriefFactory, tmp_path: Path
) -> None:
    """If the gap check only just fits, every follow-up worker is refused at once."""
    state, report, _, out = _run_with_requests_left(
        config, brief, tmp_path, 3, worker=worker_model(),
        gap=gap_check_model("f1", "f2", "f3"), questions=["a", "b"],
    )
    assert list(state.findings) == ["a", "b"]
    assert out.count("Research budget reached") == 1 and "3 sub-question(s)" in out
    assert all(unresolved_mentioning(report, q) for q in ["f1", "f2", "f3"])


def test_a_critic_cannot_start_research_the_budget_has_already_refused(
    config, brief: BriefFactory, tmp_path: Path
) -> None:
    """The observed failure: the critic has its own allowance, so it could still ask for follow-ups
    after research had run out, and every one of those workers was refused at once."""
    import asyncio
    import io

    from rich.console import Console

    from deep_research import agents
    from deep_research.research import run_research_pipeline

    config.budgets.total_tokens_limit = 1_500_000
    budget = RunBudget.from_config(config)
    budget.usage.input_tokens = config.budgets.total_tokens_limit + 1
    state = ResearchState(brief=brief(), open_subquestions=["a", "b"])
    w, g = agents.build_worker_agent(config), agents.build_gap_check_agent(config)
    s, c = agents.build_synthesis_agent(config), agents.build_critic_agent(config)
    out = io.StringIO()
    with (
        w.override(model=worker_model()), g.override(model=gap_check_model()),
        s.override(model=synthesis_model()), c.override(model=rejecting_critic_model()),
    ):
        report = asyncio.run(
            run_research_pipeline(
                w, g, s, c, state, tmp_path / "s.json", config, Console(file=out, width=300), budget
            )
        )
    text = out.getvalue()
    assert state.round == 0, "a round that cannot succeed must not be started"
    assert text.count("Research budget reached") == 1
    assert "budgets.total_tokens_limit = 1,500,000" in text
    assert unresolved_mentioning(report, "follow-up-1")
