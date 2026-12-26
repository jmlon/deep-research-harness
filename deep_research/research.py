"""Phases 3–6 (PRD §6): parallel research, gap-check follow-up rounds, synthesis, and critique.

Phase 2 ("Plan") is folded into scoping (`BriefDraft.subquestions`) rather than a separate call —
see agents.py's module docstring. Orchestration here is plain async Python (a deterministic
"blueprint" around the agent calls, per implementation-guidelines.md §8) — round-counting and
budget enforcement are code, not model judgment; `ResearchState` is saved after every step so a
crashed run can resume via `deep-research resume <state-file>`.

The critic (phase 6, PRD §10 item 2) reuses the *same* round/breadth budget as gap-check follow-
ups — a critic-driven follow-up round counts against `depth_budget` exactly like a gap-check one,
per PRD §10: "bounded by depth_budget so critique can't loop forever."
"""

from __future__ import annotations

import asyncio
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.usage import CostNotFoundWarning, RunUsage, UsageLimits
from rich.console import Console
from rich.markup import escape as rich_escape

from deep_research.agents import (
    WORKER_UNSOURCED_PROMPT,
    WorkerRequestLimitExceeded,
    render_critique_prompt,
    render_gap_check_prompt,
    render_synthesis_prompt,
    render_worker_prompt,
)
from deep_research.config import AppConfig, ModelPrice
from deep_research.mcp import McpServer, scoping_assumptions, tool_to_server, worker_instructions
from deep_research.models import (
    CriticVerdict,
    GapCheckResult,
    ResearchReport,
    ResearchState,
    Source,
    SubFinding,
)
from deep_research.tracing import span
from deep_research.verify import (
    fetched_urls,
    lost_all_sources,
    mcp_evidence,
    verify_finding,
    verify_report,
)

WORKER_ATTEMPTS = 2
"""One retry for a failed worker, per PRD §8 ("retry once, then mark that sub-question
unresolved rather than failing the whole run")."""


@dataclass(frozen=True)
class ToolSources:
    """The MCP tool sources available to workers this run (PRD §5b), pre-rendered.

    Derived once from the open servers rather than recomputed per worker: the tool→server map and
    the prompt hint are the same for every sub-question, and both are needed on every worker call —
    the hint to render the prompt, the map to attribute citations in `verify.py`.
    """

    servers: tuple[McpServer, ...] = ()
    instructions: str = ""
    tool_to_server: Mapping[str, str] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()

    @classmethod
    def from_servers(
        cls,
        servers: Sequence[McpServer],
        *,
        degradations: Sequence[str] = (),
    ) -> ToolSources:
        notes = (*degradations, *scoping_assumptions(servers))
        return cls(
            servers=tuple(servers),
            instructions=worker_instructions(list(servers)),
            tool_to_server=tool_to_server(list(servers)),
            assumptions=notes,
        )

    def stats_for(self, server_name: str | None) -> Any:
        return next((s.stats for s in self.servers if s.name == server_name), None)


NO_TOOL_SOURCES = ToolSources()
"""The web-only default: no MCP servers configured, so no MCP citation can verify (see `verify.py`)."""


def _exhausted_knob(exc: UsageLimitExceeded, *, report: bool = False) -> str:
    """Which `budgets.*` setting actually ran out, for research or for the write-up.

    Pydantic AI reports which limit was hit only in the message text, so that is what we read.
    `enforce_configured_spend` raises its own message, which names the setting itself.
    """
    message = str(exc)
    if "request_limit" in message:
        return "report_request_allowance" if report else "request_limit"
    if "cost_limit" in message or "_usd" in message:
        return "report_spend_allowance_usd" if report else "spend_limit_usd"
    return "report_token_allowance" if report else "total_tokens_limit"


def _describe_knob(knob: str, config: AppConfig) -> str:
    return f"budgets.{knob} = {getattr(config.budgets, knob):,}"


@dataclass
class RunBudget:
    """The cost/token ceilings for one pipeline run, shared by every agent call in it.

    `budgets.spend_limit_usd` / `total_tokens_limit` bound the *run*, not each call (PRD §8:
    "token/cost ceiling on the whole run"). That only works if every `agent.run(...)` accumulates
    into one `RunUsage`: a fresh `UsageLimits` per call, as this used to build, gives each of the
    ~12+ calls in a default run its own full allowance, so a "$5 limit" could bill many times it.

    Two pots over one accumulator:

    - **Research** (workers, gap checks) is capped by the configured run ceiling.
    - **The write-up** (synthesis, critique) gets `budgets.report_token_allowance` /
      `report_spend_allowance_usd` *on top of whatever research actually cost*, granted by
      `open_report_allowance()` when the write-up begins.

    That "on top of actual usage" is the whole point, and it replaces an earlier design that
    reserved a fixed fraction of the ceiling. A fraction cannot survive overshoot, and research
    overshoots: measured on a real run, 303k tokens against a 170k research ceiling, so the
    reserve was already spent before synthesis started and the run ended with the research paid
    for and no report written — the exact outcome the reserve existed to prevent. An allowance
    measured from actual usage cannot be eaten by an overrun that precedes it.

    Overshoot itself is not fixable by tightening numbers, so both ceilings are **soft**:

    - Concurrency. `worker_concurrency` requests are in flight at once, each checked against the
      accumulator as it goes, so the ceiling can be passed by roughly the concurrency factor
      before any of them notices.
    - Granularity. One worker turn that fetches a large page can add ~100k tokens by itself, so
      the limit is crossed *within* a request, not between two.

    Read the research ceiling as "stop researching soon after this", not "never exceed this".
    Exceeding it is contained, not fatal: workers return `None`, the gap check falls through,
    and the pipeline proceeds to write up what it has — which is now affordable by construction.

    Worst-case total spend is therefore research-ceiling + overshoot + report allowance. That is
    a deliberate trade: a slightly fuzzier ceiling in exchange for never paying for research and
    getting nothing back.

    Scope is one process. `deep-research resume` starts a fresh budget for the continuation,
    which is the intended reading of "per run" — the resumed leg is a new run.
    """

    usage: RunUsage = field(default_factory=RunUsage)
    research_limits: UsageLimits = field(default_factory=UsageLimits)
    report_token_allowance: int = 0
    report_spend_allowance_usd: Decimal = Decimal(0)
    report_request_allowance: int = 0
    prices: dict[str, ModelPrice] = field(default_factory=dict)
    exhausted_knob: str | None = None
    """The `budgets.*` research setting that ran out, once one has. Usage only grows, so from then
    on no research call in this run can succeed, and the pipeline stops attempting any."""

    _report_baseline_tokens: int = field(default=0, repr=False)
    _report_baseline_usd: Decimal = field(default=Decimal(0), repr=False)
    _report_baseline_requests: int = field(default=0, repr=False)
    _estimated_cost_usd: Decimal = field(default=Decimal(0), repr=False)
    _report_baseline_estimated_usd: Decimal = field(default=Decimal(0), repr=False)
    _configured_spend_limit_usd: Decimal = field(default=Decimal(0), repr=False)

    @classmethod
    def from_config(cls, config: AppConfig) -> RunBudget:
        budgets = config.budgets
        return cls(
            usage=RunUsage(),
            research_limits=UsageLimits(
                cost_limit=Decimal(str(budgets.spend_limit_usd)),
                total_tokens_limit=budgets.total_tokens_limit,
                # Explicit, because Pydantic AI defaults this to 50. Since the whole run shares
                # one accumulator, that default is a run-wide cap and it binds long before the
                # token ceiling: one worker costs dozens of requests, so a single round of
                # workers can exhaust it.
                request_limit=budgets.request_limit,
            ),
            report_token_allowance=budgets.report_token_allowance,
            report_spend_allowance_usd=Decimal(str(budgets.report_spend_allowance_usd)),
            report_request_allowance=budgets.report_request_allowance,
            prices=dict(config.prices),
            _configured_spend_limit_usd=Decimal(str(budgets.spend_limit_usd)),
        )

    def open_report_allowance(self) -> None:
        """Grant a fresh write-up allowance, measured from everything spent so far.

        Called immediately before each synthesis. Re-granting it per write-up pass is
        deliberate: when the critic sends the run back for another research round, that round
        bills against the research ceiling, and the report it then produces needs its own
        allowance rather than the remains of the previous pass's.
        """
        self._report_baseline_tokens = self.usage.total_tokens
        self._report_baseline_usd = Decimal(str(self.usage.cost or 0))
        self._report_baseline_requests = self.usage.requests
        self._report_baseline_estimated_usd = self._estimated_cost_usd

    @property
    def report_limits(self) -> UsageLimits:
        """Ceilings for synthesis/critique: the baseline at `open_report_allowance()` + allowance."""
        return UsageLimits(
            total_tokens_limit=self._report_baseline_tokens + self.report_token_allowance,
            cost_limit=self._report_baseline_usd + self.report_spend_allowance_usd,
            # Requests need the same baseline treatment as tokens and USD. Omitting it left the
            # write-up on Pydantic AI's default of 50 counted across the *whole* run, so a run
            # that had already spent 50 requests on research could not issue one for the report -
            # and the failure was reported as the token allowance being too small, which it was
            # not.
            #
            # An allowance of 0 means "not configured", not "no requests": a budget built directly
            # rather than through `from_config` leaves requests unconstrained instead of being
            # unable to issue a single one. `BudgetsConfig` requires > 0, so a real config can
            # never land here.
            request_limit=(
                self._report_baseline_requests + self.report_request_allowance
                if self.report_request_allowance > 0
                else None
            ),
        )

    # ------------------------------------------------------------------ configured prices
    def charge(self, model: str, before_input: int, before_output: int) -> None:
        """Bill one completed call against `prices`, if that model has a configured rate.

        Called with the token counts read *before* the call, because every agent shares one
        accumulator: the delta is this call's usage. Kept for direct callers/tests; concurrent
        pipeline calls use `charge_response()` per `ModelResponse` to avoid cross-worker overlap.

        A no-op when genai-prices already priced the run (`usage.cost` set) or the model has no
        configured rate: a measured cost is never overwritten by a hand-entered one.
        """
        if self.usage.cost is not None:
            return
        price = self.prices.get(model)
        if price is None:
            return
        self._estimated_cost_usd += price.cost_usd(
            max(0, self.usage.input_tokens - before_input),
            max(0, self.usage.output_tokens - before_output),
        )

    def charge_response(self, model: str, response_usage: Any) -> None:
        """Bill a single `ModelResponse`'s usage if genai-prices did not already price it.

        Billing per response avoids double-counting across concurrent workers sharing one
        `RunUsage` accumulator and supports mixed priced/unpriced models in the same run.
        """
        if getattr(response_usage, "cost", None) is not None:
            return
        price = self.prices.get(model)
        if price is None:
            return
        self._estimated_cost_usd += price.cost_usd(
            max(0, int(getattr(response_usage, "input_tokens", 0) or 0)),
            max(0, int(getattr(response_usage, "output_tokens", 0) or 0)),
        )

    @property
    def cost_is_estimated(self) -> bool:
        """True when any portion of the figure came from `prices`, not measured provider pricing."""
        return self._estimated_cost_usd > 0

    def enforce_configured_spend(self, *, report: bool) -> None:
        """Stop the run when measured + configured-price spend reaches the ceiling.

        Pydantic AI enforces `cost_limit` from its own pricing data, so unpriced models enforce
        nothing on their own — which is exactly when `prices` applies. Raising
        `UsageLimitExceeded` matches what the rest of the pipeline already handles: workers give
        up, the gap check falls through, and the write-up reports a sizing problem.
        """
        if self._estimated_cost_usd <= 0 or not self.prices:
            return

        total_cost = (self.usage.cost or Decimal(0)) + self._estimated_cost_usd
        if report:
            ceiling = (
                self._report_baseline_usd
                + self._report_baseline_estimated_usd
                + self.report_spend_allowance_usd
            )
            knob = "budgets.report_spend_allowance_usd"
        else:
            ceiling = self._configured_spend_limit_usd
            knob = "budgets.spend_limit_usd"

        if ceiling > 0 and total_cost >= ceiling:
            raise UsageLimitExceeded(
                f"Estimated cost ${total_cost:.4f} reached the {knob} of "
                f"${ceiling:.4f}. This estimate comes from the `prices` section of config.yaml, "
                "because genai-prices has no data for this model."
            )

    def spent_usd(self) -> float:
        """What this run has cost so far (measured + any configured-price estimate).

        Check `cost_is_estimated` before presenting it as purely measured.
        """
        return float((self.usage.cost or Decimal(0)) + self._estimated_cost_usd)


async def _run_metered(
    agent: Agent[None, Any],
    prompt: str,
    *,
    budget: RunBudget,
    model: str,
    limits: UsageLimits,
    report: bool = False,
    message_history: Sequence[ModelMessage] = (),
) -> Any:
    """Run an agent, billing each `ModelResponse` independently to avoid concurrent overcounting.

    Remaining unbilled responses are charged in `finally` without enforcing the configured-price
    ceiling so a stop never masks the real exception that ended the call.
    """
    seen_messages = len(message_history)  # those were billed by the run that made them

    def _bill_new(messages: Sequence[Any]) -> None:
        nonlocal seen_messages
        if len(messages) <= seen_messages:
            return
        for msg in messages[seen_messages:]:
            if isinstance(msg, ModelResponse):
                budget.charge_response(model, msg.usage)
        seen_messages = len(messages)

    async with agent.iter(
        prompt, message_history=list(message_history) or None, usage=budget.usage, usage_limits=limits
    ) as agent_run:
        try:
            async for _node in agent_run:
                _bill_new(agent_run.all_messages())
                budget.enforce_configured_spend(report=report)
        finally:
            _bill_new(agent_run.all_messages())
        budget.enforce_configured_spend(report=report)
        return agent_run.result


def _count_citations(finding: SubFinding, dropped: list[Source], sources: ToolSources) -> None:
    """Attribute surviving and dropped citations to their server, for the §11 ledger.

    Both halves matter: a server that is called often and cited never is wrongly scoped or wrongly
    described, and one whose citations are routinely *dropped* is being hallucinated against.
    """
    for source in finding.sources:
        stats = sources.stats_for(source.server) if source.kind == "mcp" else None
        if stats is not None:
            stats.citations_kept += 1
    for source in dropped:
        stats = sources.stats_for(source.server) if source.kind == "mcp" else None
        if stats is not None:
            stats.citations_dropped += 1


def _verified(
    result: Any, sources: ToolSources
) -> tuple[SubFinding, list[Source]]:
    """Check a worker's answer against its own message history. Returns `(finding, dropped)`."""
    messages = result.all_messages()
    finding = verify_finding(
        result.output,
        fetched_urls(messages, exclude_tools=sources.tool_to_server.keys()),
        mcp_evidence(messages, sources.tool_to_server),
    )
    kept = {(s.kind, s.server, s.identifier) for s in finding.sources}
    return finding, [s for s in result.output.sources if (s.kind, s.server, s.identifier) not in kept]


async def _ask_for_sources(
    worker_agent: Agent[None, SubFinding],
    subquestion: str,
    unsourced: Any,
    dropped: list[Source],
    config: AppConfig,
    budget: RunBudget,
    console: Console,
    sources: ToolSources,
) -> tuple[SubFinding, list[Source]] | None:
    """Give a worker that retrieved none of its sources one chance to do so.

    Continues the same conversation, so what it already found is not paid for twice. In a real run
    two of six workers answered from search results alone, and one of those answers was wrong.
    Returns `None` if there is still no verified source; the caller then keeps the first answer.
    """
    console.print(
        f"[dim]No cited source was actually retrieved for '{rich_escape(subquestion)}' "
        "— asking the worker to fetch them...[/]"
    )
    prompt = WORKER_UNSOURCED_PROMPT.format(
        sources="\n".join(f"- {label}" for label in dict.fromkeys(s.label() for s in dropped))
    )
    try:
        result = await _run_metered(
            worker_agent,
            prompt,
            budget=budget,
            model=config.model.researcher,
            limits=budget.research_limits,
            message_history=unsourced.all_messages(),
        )
    except UsageLimitExceeded as exc:
        budget.exhausted_knob = budget.exhausted_knob or _exhausted_knob(exc)
        return None
    except Exception as exc:  # noqa: BLE001 — the first answer still stands, marked as unsourced
        console.print(f"[dim]That failed ({rich_escape(str(exc))}); keeping the unsourced answer.[/]")
        return None
    finding, still_dropped = _verified(result, sources)
    return (finding, still_dropped) if finding.sources else None


async def _research_one(
    worker_agent: Agent[None, SubFinding],
    subquestion: str,
    state: ResearchState,
    config: AppConfig,
    budget: RunBudget,
    console: Console,
    sources: ToolSources = NO_TOOL_SOURCES,
) -> SubFinding | None:
    """Research one sub-question. Returns `None` if it couldn't be answered.

    A failure is contained — one bad worker shouldn't sink the round — but it is *not* recorded
    as an empty finding: that would occupy a breadth-budget slot, block the sub-question from
    ever being retried on resume, and pad the report with a finding that says nothing. The
    caller records failures as unresolved instead.
    """
    prompt = render_worker_prompt(subquestion, state.brief, sources.instructions)
    with span(config, "worker: {subquestion}", subquestion=subquestion, round=state.round) as sp:
        for attempt in range(1, WORKER_ATTEMPTS + 1):
            try:
                result = await _run_metered(
                    worker_agent,
                    prompt,
                    budget=budget,
                    model=config.model.researcher,
                    limits=budget.research_limits,
                )
                finding, dropped = _verified(result, sources)
                asked_for_sources = lost_all_sources(finding)
                if asked_for_sources:
                    finding, dropped = await _ask_for_sources(
                        worker_agent, subquestion, result, dropped, config, budget, console, sources
                    ) or (finding, dropped)
                _count_citations(finding, dropped, sources)
                sp.set_attributes(
                    {
                        "confidence": finding.confidence,
                        "sources_kept": len(finding.sources),
                        "sources_dropped": len(dropped),
                        "mcp_sources_kept": sum(1 for s in finding.sources if s.kind == "mcp"),
                        "attempts": attempt,
                        "asked_for_sources": asked_for_sources,
                    }
                )
                return finding
            except UsageLimitExceeded as exc:
                # The run's budget is spent; a retry would fail identically and every sibling
                # worker is about to hit the same wall. Give up on this one immediately;
                # `research_round` reports it once for all of them.
                budget.exhausted_knob = budget.exhausted_knob or _exhausted_knob(exc)
                sp.set_attributes({"error": str(exc), "attempts": attempt, "budget_exhausted": True})
                return None
            except WorkerRequestLimitExceeded as exc:
                # It had its full allowance and would spend another on a retry.
                sp.set_attributes({"error": str(exc), "attempts": attempt})
                console.print(
                    f"[yellow]Worker gave up on:[/] {rich_escape(subquestion)} [dim]({rich_escape(str(exc))})[/]"
                )
                return None
            except Exception as exc:  # noqa: BLE001 — contained on purpose, see the docstring
                if attempt < WORKER_ATTEMPTS:
                    console.print(
                        f"[dim]Worker failed on '{rich_escape(subquestion)}' ({rich_escape(str(exc))}) "
                        "— retrying once...[/]"
                    )
                    continue
                sp.set_attributes({"error": str(exc), "attempts": attempt})
                console.print(
                    f"[yellow]Worker failed on:[/] {rich_escape(subquestion)} "
                    f"[dim]({rich_escape(str(exc))})[/]"
                )
                return None
    return None


async def research_round(
    worker_agent: Agent[None, SubFinding],
    subquestions: list[str],
    state: ResearchState,
    state_path: Path,
    config: AppConfig,
    budget: RunBudget,
    console: Console,
    sources: ToolSources = NO_TOOL_SOURCES,
) -> tuple[dict[str, SubFinding], list[str]]:
    """Research every sub-question concurrently. Returns `(findings, failed_subquestions)`.

    Each finding is moved from the queue into `state.findings` and checkpointed as soon as its
    worker finishes, so an interrupted round loses only the workers still running. A failed
    sub-question stays queued until the round ends, so a resume after an interruption retries it,
    and is then recorded as unresolved.

    Once a worker finds the research budget spent, those still waiting are not started.
    """
    before = dict(state.findings)
    failed_before_limit: set[str] = set()
    semaphore = asyncio.Semaphore(max(1, config.budgets.worker_concurrency))

    async def bounded(subquestion: str) -> tuple[str, SubFinding | None]:
        async with semaphore:
            if budget.exhausted_knob is not None:
                return subquestion, None
            finding = await _research_one(
                worker_agent, subquestion, state, config, budget, console, sources
            )
        if finding is not None:
            state.findings[subquestion] = finding
            state.open_subquestions = [q for q in state.open_subquestions if q != subquestion]
            _clear_resolved(state)
            try:
                state.save(state_path)
            except OSError as exc:
                # Raising here would cancel every other worker in the round. The caller saves
                # again when the round ends, and a persistent problem surfaces there.
                console.print(f"[yellow]Could not checkpoint a finding:[/] {rich_escape(str(exc))}")
        elif budget.exhausted_knob is None:
            failed_before_limit.add(subquestion)  # already reported, and not the budget's doing
        return subquestion, finding

    with span(config, "research round {round}", round=state.round, subquestion_count=len(subquestions)):
        results = await asyncio.gather(*(bounded(q) for q in subquestions))

    findings = {q: f for q, f in results if f is not None}
    # Workers finish in any order; report them in the order they were asked.
    state.findings = {**before, **findings}
    failed = [q for q, f in results if f is None]
    for question in failed:
        gave_up = question in failed_before_limit or budget.exhausted_knob is None
        _record_unresolved(state, [question], "the worker failed" if gave_up else _stop_reason(state, budget))
    if budget.exhausted_knob is not None:
        cut_off = sum(1 for q in failed if q not in failed_before_limit)
        console.print(
            f"[yellow]Research budget reached[/] ({_describe_knob(budget.exhausted_knob, config)}): "
            f"{cut_off} sub-question(s) not researched. No more research will be attempted in this run.\n"
            f"[dim]To research them, raise budgets.{budget.exhausted_knob} and resume with "
            "--spend-limit-usd once this run finishes.[/]"
        )
    return findings, failed


async def run_gap_check(
    gap_check_agent: Agent[None, GapCheckResult], state: ResearchState, config: AppConfig, budget: RunBudget
) -> GapCheckResult:
    prompt = render_gap_check_prompt(state)
    with span(config, "gap-check round {round}", round=state.round) as sp:
        result = await _run_metered(
            gap_check_agent, prompt, budget=budget, model=config.model.lead, limits=budget.research_limits
        )
        sp.set_attribute("follow_up_count", len(result.output.follow_up_subquestions))
        return result.output


async def run_synthesis(
    synthesis_agent: Agent[None, ResearchReport],
    state: ResearchState,
    config: AppConfig,
    budget: RunBudget,
    critic_issues: list[str] | None = None,
) -> ResearchReport:
    """Write (or rewrite) the report. `critic_issues` carries a failed critique into the prompt."""
    prompt = render_synthesis_prompt(state, critic_issues or ())
    with span(
        config,
        "synthesize",
        round=state.round,
        findings_count=len(state.findings),
        revision=bool(critic_issues),
    ):
        result = await _run_metered(
            synthesis_agent, prompt, budget=budget, model=config.model.lead,
            limits=budget.report_limits, report=True,
        )
        return result.output


async def run_critique(
    critic_agent: Agent[None, CriticVerdict],
    state: ResearchState,
    report: ResearchReport,
    config: AppConfig,
    budget: RunBudget,
) -> CriticVerdict:
    prompt = render_critique_prompt(state, report)
    with span(config, "critique attempt {attempt}", attempt=state.critic_rounds + 1) as sp:
        result = await _run_metered(
            critic_agent, prompt, budget=budget, model=config.model.critic,
            limits=budget.report_limits, report=True,
        )
        sp.set_attributes({"passed": result.output.passed, "issue_count": len(result.output.issues)})
        return result.output


MAX_REPORT_REVISIONS = 2
"""Rewrite-only passes the critic loop may spend on writing problems (PRD §10 item 2).

The critic distinguishes issues that need more research (it proposes follow-ups) from issues
with the writing itself (it doesn't — "more research can't fix a writing problem"). The loop
below researches the former, but for the latter its only remedy used to be shipping as-is: a
real run shipped a 4KB draft that ignored most of its 8 findings because the critic's 5 issues
were all writing problems. A rewrite pass — re-running synthesis with the critic's issues in
the prompt — is what actually fixes those. Bounded, because a synthesis model and a critic
model can genuinely disagree, and ping-ponging drafts between them burns the report allowance
without converging; after this many rewrites the draft ships with the critic's issues noted,
same as before.
"""

UNVERIFIED_NOTE = (
    "The report was not independently reviewed: the run's budget was spent before the critic "
    "could check it. Treat its claims as unverified."
)

CRITIC_FAILED_NOTE = (
    "The report was not independently reviewed: the critic failed to run. Treat its claims as "
    "unverified."
)

GAP_CHECK_FAILED_NOTE = (
    "Coverage was not checked for gaps after the last research round: the gap check failed to run."
)


async def _gap_check_or_skip(
    gap_check_agent: Agent[None, GapCheckResult],
    state: ResearchState,
    config: AppConfig,
    budget: RunBudget,
    console: Console,
    notes: list[str],
) -> GapCheckResult | None:
    """Look for gaps, or return `None` if that couldn't be done.

    Either failure is a reason to stop looking for more work, not to throw away the findings. A
    failure other than the budget is added to `notes`, for the report's `unresolved` list.
    """
    try:
        return await run_gap_check(gap_check_agent, state, config, budget)
    except UsageLimitExceeded as exc:
        budget.exhausted_knob = budget.exhausted_knob or _exhausted_knob(exc)
        console.print(
            "[yellow]Research budget reached before the gap check could finish[/] "
            f"({_describe_knob(budget.exhausted_knob, config)})."
        )
    except Exception as exc:  # noqa: BLE001 — contained on purpose, see the docstring
        console.print(f"[yellow]Gap check failed — continuing without it:[/] {rich_escape(str(exc))}")
        notes.append(GAP_CHECK_FAILED_NOTE)
    return None


async def _critique_or_skip(
    critic_agent: Agent[None, CriticVerdict],
    state: ResearchState,
    report: ResearchReport,
    config: AppConfig,
    budget: RunBudget,
    console: Console,
) -> tuple[CriticVerdict, bool]:
    """Critique the draft. Returns `(verdict, skipped)`.

    Losing the whole report because it couldn't be *reviewed* — no budget left, or the critic's
    provider is down — would be the worst of both outcomes — the expensive part is already paid for. An unverified report that
    says so is more useful than no report, and saying so is the honest half (PRD §10).
    """
    try:
        return await run_critique(critic_agent, state, report, config, budget), False
    except UsageLimitExceeded as exc:
        console.print(
            f"[yellow]Budget reached before the report could be critiqued:[/] {rich_escape(str(exc))}"
        )
        verdict = CriticVerdict(
            passed=False, issues=[UNVERIFIED_NOTE], follow_up_subquestions=[], reasoning=str(exc)
        )
        return verdict, True
    except Exception as exc:  # noqa: BLE001 — contained on purpose, see the docstring
        console.print(
            f"[yellow]The critic failed — shipping the report unreviewed:[/] {rich_escape(str(exc))}\n"
            "[dim]Re-run the write-up and review later with: deep-research resume --force <state-file>[/]"
        )
        verdict = CriticVerdict(
            passed=False, issues=[CRITIC_FAILED_NOTE], follow_up_subquestions=[], reasoning=str(exc)
        )
        return verdict, True


def budget_exhausted(state: ResearchState) -> bool:
    """Whether either budget in the brief leaves no room for another round of research.

    Public because the CLI reports it in run metrics and uses it to decide whether a resume can
    make progress — one definition of "out of budget", not a copy per caller.
    """
    return state.round >= state.brief.depth_budget or len(state.findings) >= state.brief.breadth_budget


def _breadth_reason(state: ResearchState) -> str:
    return f"breadth limit of {state.brief.breadth_budget} sub-questions reached"


def _stop_reason(state: ResearchState, budget: RunBudget) -> str:
    """Which limit is preventing any more research, in the terms the operator would change."""
    if budget.exhausted_knob is not None:
        return f"research budget reached: budgets.{budget.exhausted_knob}"
    if len(state.findings) >= state.brief.breadth_budget:
        return _breadth_reason(state)
    return f"depth limit of {state.brief.depth_budget} follow-up rounds reached"


_FILLER_WORDS = frozenset(
    ["about", "an", "and", "any", "are", "as", "at", "be", "been", "between", "by", "can", "could", "did", "do", "does", "each", "eg", "for", "from", "had", "has", "have", "how", "ie", "if", "in", "include", "including", "into", "is", "it", "its", "may", "must", "of", "on", "or", "per", "should", "than", "that", "the", "their", "then", "there", "these", "this", "those", "to", "use", "used", "using", "versus", "vs", "was", "were", "what", "when", "where", "which", "who", "why", "will", "with", "without", "would"]
)


def _key_words(question: str) -> set[str]:
    """The words that carry a question's topic, cut to a stem so "asserted" matches "assertion"."""
    words = re.findall(r"[^\W_]+", question.lower())
    return {word[:6] for word in words if len(word) > 1 and word not in _FILLER_WORDS}


def is_rewording(question: str, others: Iterable[str]) -> bool:
    """Whether `question` looks like one of `others` in different words.

    Compares shared key words against the shorter question. In a real run's 14 questions, true
    rewordings shared 74-91% and every other pair at most 38%. It is still a guess ("... in France"
    and "... in Germany" look alike), so use it to order or label questions, never to discard one.
    """
    words = _key_words(question)
    for other in others:
        other_words = _key_words(other)
        shorter = min(len(words), len(other_words))
        if shorter >= 5 and len(words & other_words) >= 0.6 * shorter:
            return True
    return False


def _supported_questions(state: ResearchState) -> list[str]:
    """Answered questions whose answer kept a source; a rewording of any other is worth asking."""
    return [q for q, finding in state.findings.items() if not lost_all_sources(finding)]


def unresolved_by_priority(state: ResearchState) -> list[str]:
    """The unresolved sub-questions, rewordings last, so they don't take slots from new questions.

    The brief's own sub-questions always go first: they were planned to be distinct.
    """
    planned = [q for q in state.unresolved_subquestions if q in state.brief.subquestions]
    fresh, rewordings = list(planned), []
    for question in state.unresolved_subquestions:
        if question not in planned:
            repeated = is_rewording(question, [*_supported_questions(state), *fresh])
            (rewordings if repeated else fresh).append(question)
    return fresh + rewordings


def _unresolved_line(state: ResearchState, question: str) -> str:
    """How the report lists a sub-question that was never researched, and why."""
    notes = [state.unresolved_reasons.get(question, "")]
    if question not in state.brief.subquestions and is_rewording(question, _supported_questions(state)):
        notes.append("similar to a question answered above")
    detail = "; ".join(filter(None, notes))
    return f"Not researched ({detail}): {question}" if detail else f"Not researched: {question}"


def _record_unresolved(state: ResearchState, subquestions: list[str], reason: str) -> None:
    """Remember sub-questions a budget cut off, so the report can admit to them.

    Called at every point where the pipeline drops planned work: the breadth-truncated tail of
    a research batch, and the follow-ups a gap-check or a critique proposed that didn't fit.
    Without this the drop is invisible — `open_subquestions` is emptied each round, so by
    synthesis time nothing distinguishes "covered everything" from "ran out of budget".
    """
    for question in subquestions:
        if question in state.findings:
            continue
        if question not in state.unresolved_subquestions:
            state.unresolved_subquestions.append(question)
        state.unresolved_reasons[question] = reason


def _clear_resolved(state: ResearchState) -> None:
    """Drop anything from the unresolved list that has since been answered.

    A sub-question can land in `unresolved_subquestions` (a worker failed, or a budget skipped
    it) and then be researched successfully on a later round or a resumed run. Without this it
    would be reported as both a finding and a gap.
    """
    state.unresolved_subquestions = [q for q in state.unresolved_subquestions if q not in state.findings]
    state.unresolved_reasons = {
        q: reason for q, reason in state.unresolved_reasons.items() if q in state.unresolved_subquestions
    }


def _fit_follow_ups(state: ResearchState, proposed: list[str]) -> list[str]:
    """The follow-ups that fit in the remaining breadth budget; the rest are recorded as unresolved."""
    candidates = [q for q in proposed if q not in state.findings]
    remaining_slots = max(0, state.brief.breadth_budget - len(state.findings))
    _record_unresolved(state, candidates[remaining_slots:], _breadth_reason(state))
    return candidates[:remaining_slots]


def _quiet_cost_warning_when_config_prices_cover_the_run(config: AppConfig) -> None:
    """Silence Pydantic AI's `CostNotFoundWarning` when `config.prices` covers every role's model.

    That warning means Pydantic AI's own `cost_limit` can't be enforced because `genai-prices`
    has no data for a model — which is exactly the situation `config.prices` exists for: the
    harness charges every call at the configured rates and enforces the USD ceilings itself
    (`RunBudget.charge` / `enforce_configured_spend`). With an entry for every role, the warning
    tells the operator to fix something that is already handled, once per run, mid-output.

    Suppressed only when *all three* roles are covered: with a partially filled `prices:` block
    the warning is still doing its job for the uncovered model, so it stays.
    """
    roles = (config.model.lead, config.model.researcher, config.model.critic)
    if all(model in config.prices for model in roles):
        warnings.filterwarnings("ignore", category=CostNotFoundWarning)


async def run_research_pipeline(
    worker_agent: Agent[None, SubFinding],
    gap_check_agent: Agent[None, GapCheckResult],
    synthesis_agent: Agent[None, ResearchReport],
    critic_agent: Agent[None, CriticVerdict],
    state: ResearchState,
    state_path: Path,
    config: AppConfig,
    console: Console,
    budget: RunBudget | None = None,
    sources: ToolSources = NO_TOOL_SOURCES,
) -> ResearchReport:
    """Drive `state` to `"done"`, checkpointing after every step (PRD §7, §9 — recitation).

    Budget note: `open_subquestions` is a work *queue*, emptied as each round completes, so it
    can't answer "what did we never get to". Anything a budget cuts off — a breadth-truncated
    batch, follow-ups a gap-check or critique proposed that didn't fit — is recorded in
    `state.unresolved_subquestions` instead, handed to synthesis, and folded into the report's
    `unresolved` list deterministically at the end (PRD §10(b): every brief sub-question is
    either addressed or explicitly listed as unresolved).

    Resume note: if a crash lands between an LLM call finishing and its downstream state being
    saved (a gap-check's follow-ups, a critique's verdict), the resumed run treats that step as
    not having happened and moves on to the next phase in sequence — a deliberate, documented
    "lose at most one round of cheap LLM judgment, never re-do finished research" tradeoff.
    """
    budget = budget if budget is not None else RunBudget.from_config(config)
    with warnings.catch_warnings():
        _quiet_cost_warning_when_config_prices_cover_the_run(config)
        return await _run_research_pipeline_inner(
            worker_agent,
            gap_check_agent,
            synthesis_agent,
            critic_agent,
            state,
            state_path,
            config,
            console,
            budget,
            sources,
        )


async def _run_research_pipeline_inner(
    worker_agent: Agent[None, SubFinding],
    gap_check_agent: Agent[None, GapCheckResult],
    synthesis_agent: Agent[None, ResearchReport],
    critic_agent: Agent[None, CriticVerdict],
    state: ResearchState,
    state_path: Path,
    config: AppConfig,
    console: Console,
    budget: RunBudget,
    sources: ToolSources,
) -> ResearchReport:
    run_notes: list[str] = []
    # Handle resuming a completed run whose `--depth-budget` was raised while room remains.
    if state.status == "gap_checking" and not state.open_subquestions and not budget_exhausted(state):
        console.print("[dim]Checking for gaps after raised depth budget...[/]")
        gap = await _gap_check_or_skip(gap_check_agent, state, config, budget, console, run_notes)
        if gap is not None:
            follow_ups = _fit_follow_ups(state, gap.follow_up_subquestions)
            if follow_ups:
                console.print(f"[dim]{rich_escape(gap.reasoning)}[/]")
                state.round += 1
                state.open_subquestions = follow_ups
                state.save(state_path)

    while state.open_subquestions and state.status != "done":
        remaining_slots = max(0, state.brief.breadth_budget - len(state.findings))
        batch = state.open_subquestions[:remaining_slots]
        skipped = state.open_subquestions[remaining_slots:]
        if skipped:
            console.print(f"[dim]Breadth budget reached — skipping {len(skipped)} sub-question(s) this round.[/]")
            _record_unresolved(state, skipped, _breadth_reason(state))

        console.print(f"[bold]Round {state.round}[/]: researching {len(batch)} sub-question(s)...")
        state.status = "researching"
        state.save(state_path)

        await research_round(worker_agent, batch, state, state_path, config, budget, console, sources)
        _clear_resolved(state)
        state.open_subquestions = []
        state.save(state_path)

        if budget_exhausted(state) or budget.exhausted_knob is not None:
            break

        console.print("[dim]Checking for gaps...[/]")
        state.status = "gap_checking"
        state.save(state_path)

        gap = await _gap_check_or_skip(gap_check_agent, state, config, budget, console, run_notes)
        if gap is None:
            break  # fall through to synthesis on what we have
        follow_ups = _fit_follow_ups(state, gap.follow_up_subquestions)

        if not follow_ups:
            state.save(state_path)
            break

        console.print(f"[dim]{rich_escape(gap.reasoning)}[/]")
        state.round += 1
        state.open_subquestions = follow_ups
        state.save(state_path)

    console.print("[bold]Synthesizing report...[/]")
    state.status = "synthesizing"
    state.save(state_path)
    budget.open_report_allowance()
    try:
        report = await run_synthesis(synthesis_agent, state, config, budget)
    except UsageLimitExceeded as exc:
        # The write-up had a guaranteed allowance and still could not finish, so this is a
        # sizing problem, not research having eaten the budget. Say which knob to turn.
        # Name the allowance that actually ran out. Pointing at the token knob when the run hit
        # the request ceiling sends you tuning a number that was never the constraint.
        knob = _exhausted_knob(exc, report=True)
        console.print(
            f"[red]The report allowance was not enough to write the report:[/] {rich_escape(str(exc))}\n"
            f"[dim]Raise budgets.{knob} in config.yaml, then resume — findings are checkpointed "
            "and will not be re-researched.[/]"
        )
        raise

    report, dropped_report_notes = verify_report(report, state)
    for note in dropped_report_notes:
        console.print(f"[yellow]{rich_escape(note)}[/]")

    state.report, state.report_saved = report, False

    console.print("[bold]Critiquing draft report...[/]")
    state.status = "critiquing"
    state.save(state_path)
    verdict, critique_skipped = await _critique_or_skip(critic_agent, state, report, config, budget, console)
    state.critic_rounds += 1
    state.critic_passed = verdict.passed
    state.save(state_path)

    revisions_left = MAX_REPORT_REVISIONS
    unsynthesized_findings = False
    while not verdict.passed and not critique_skipped:
        console.print(
            f"[yellow]Critic found issues:[/] {rich_escape('; '.join(verdict.issues))}"
        )

        can_research = not budget_exhausted(state) and budget.exhausted_knob is None
        follow_ups = _fit_follow_ups(state, verdict.follow_up_subquestions) if can_research else []
        if follow_ups:
            state.round += 1
            state.status = "researching"
            state.open_subquestions = follow_ups
            state.save(state_path)

            findings, _ = await research_round(
                worker_agent, follow_ups, state, state_path, config, budget, console, sources
            )
            if findings:
                unsynthesized_findings = True
            _clear_resolved(state)
            state.open_subquestions = []
            state.save(state_path)
            console.print("[bold]Re-synthesizing report...[/]")
        elif revisions_left > 0:
            # Nothing to research — the issues are with the writing, or the budget can't afford
            # more research. Either way a rewrite against the critic's issues is still cheap
            # (report allowance, not research budget) and is the only remedy that can help.
            if not can_research:
                # Record what the critic wanted researched and couldn't be, so the report names
                # the specific gap rather than only the complaint about it.
                _record_unresolved(state, verdict.follow_up_subquestions, _stop_reason(state, budget))
            revisions_left -= 1
            state.save(state_path)
            console.print("[bold]Revising the report against the critic's issues...[/]")
        else:
            console.print(
                f"[dim]Critic still unsatisfied after {MAX_REPORT_REVISIONS} revision(s) — "
                f"shipping with its issues noted.[/]"
            )
            if not can_research:
                _record_unresolved(state, verdict.follow_up_subquestions, _stop_reason(state, budget))
            state.save(state_path)
            break

        state.status = "synthesizing"
        state.save(state_path)
        budget.open_report_allowance()
        try:
            # The failed critique feeds the rewrite on both paths: after a research round it
            # says what the previous draft got wrong; on a pure revision it is the entire
            # reason synthesis is running again.
            report = await run_synthesis(synthesis_agent, state, config, budget, critic_issues=verdict.issues)
            unsynthesized_findings = False
            report, dropped_report_notes = verify_report(report, state)
            for note in dropped_report_notes:
                console.print(f"[yellow]{rich_escape(note)}[/]")
            state.report = report
        except UsageLimitExceeded as exc:
            # Keep the previous draft rather than losing the run: it's a report built from
            # fewer findings, which is exactly what `unresolved` is for.
            console.print(
                f"[yellow]Budget reached before the report could be rewritten:[/] {rich_escape(str(exc))}"
            )
            break
        except Exception as exc:  # noqa: BLE001 — same reasoning: a finished draft beats no report
            console.print(
                f"[yellow]Rewriting the report failed — keeping the previous draft:[/] {rich_escape(str(exc))}"
            )
            break

        console.print("[bold]Re-critiquing draft report...[/]")
        state.status = "critiquing"
        state.save(state_path)
        verdict, critique_skipped = await _critique_or_skip(critic_agent, state, report, config, budget, console)
        state.critic_rounds += 1
        state.critic_passed = verdict.passed
        state.save(state_path)

    # Fold everything the run couldn't finish into `unresolved` in code rather than trusting the
    # synthesis agent to have honoured the prompt. Same reasoning as the critic (PRD §10): if the
    # honesty of the report matters, don't leave it to model judgment. Budget-truncated
    # sub-questions are reported whether or not the critic passed.
    unresolved = list(report.unresolved)

    def _add(item: str) -> None:
        if item not in unresolved:
            unresolved.append(item)

    # The synthesis prompt tells the model *not* to list these, precisely so this merge can be
    # an unconditional append: the two lists have disjoint jobs (the model reports gaps in what
    # was researched, the harness reports what was never researched at all). Trying instead to
    # detect and skip duplicates by substring was worse than useless — a one-word sub-question
    # like "b" matches the "b" in "budget" and gets silently dropped from the report.
    for question in state.unresolved_subquestions:
        _add(_unresolved_line(state, question))
    for question, finding in state.findings.items():
        if lost_all_sources(finding):
            _add(f"Answered without a verified source, so treat the answer as unconfirmed: {question}")
    for note in (*run_notes, *dropped_report_notes):
        _add(note)
    if not verdict.passed:
        for issue in verdict.issues:
            _add(issue)

    assumptions = list(report.assumptions)
    for note in sources.assumptions:
        if note not in assumptions:
            assumptions.append(note)

    updates: dict[str, Any] = {}
    if unresolved != report.unresolved:
        updates["unresolved"] = unresolved
    if assumptions != report.assumptions:
        updates["assumptions"] = assumptions
    if updates:
        report = report.model_copy(update=updates)

    state.report = report
    state.status = "synthesizing" if unsynthesized_findings else "done"
    state.save(state_path)
    return report
