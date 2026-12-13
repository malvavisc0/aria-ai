"""Guardrails against system-prompt bloat and rule duplication regressions.

These tests compile each agent's full system prompt the way it would be
assembled at runtime and assert:

- **Budget**: resident (identity markdown, excluding runtime extras) word
  count stays under an explicit cap (post-cleanup size + ~10% headroom).
  Resident-only keeps the guardrail deterministic across machines/CI. Fails
  if bloat returns.
- **Duplication**: no paragraph in an agent's own markdown is near-identical
  to a paragraph in a base section it loads (guard for when shared base
  sections are reintroduced; aria currently loads none). Fails with the
  offending fragment names.
- **Unresolved placeholders**: no ``{{...}}`` survives in a compiled prompt.
"""

import re
from pathlib import Path

import pytest

from aria.agents.aria import ChatterAgent
from aria.agents.instructions import load_agent_instructions
from aria.agents.prompt_enhancer import PromptEnhancerAgent

INSTRUCTIONS_DIR = Path(__file__).parent.parent
BASE_DIR = INSTRUCTIONS_DIR / "base"

_PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")

# Resident-only (identity markdown, no runtime extras) word-count budgets =
# post-consolidation baseline + ~10% headroom. Measured on resident content
# only so the guardrail tracks markdown bloat, not environment-dependent
# extras (managed binaries / venv table).
ARIA_BUDGET_WORDS = 920  # resident baseline 879 (tool inventory + classify gate)
PROMPT_ENHANCER_BUDGET_WORDS = 280  # resident baseline 242 (concision pass: 545 → 242)

# A paragraph in an agent md that is >40% token-overlap (Jaccard) with a
# paragraph in a base section it loads counts as duplicated. Baseline
# post-dedup max is ~0.19, so this catches reintroduced near-verbatim rules.
DUPLICATION_JACCARD_THRESHOLD = 0.4

# Per-agent base-section configuration as each agent actually loads it.
# aria loads no base sections since the 4B consolidation (everything lives
# in aria.md); prompt_enhancer has always passed an explicit empty list.
_AGENT_RESIDENT_BASE: dict[str, list[str] | None] = {
    "aria": [],
    "prompt_enhancer": [],
}

# Base sections each duplication-scanned agent loads (explicit, for the scan).
# Empty until shared base sections are reintroduced.
_AGENT_BASE_SECTIONS = {
    "aria": [],
}


def _word_count(text: str) -> int:
    return len(text.split())


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 30]


def _norm_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[#*`|>\[\]()\"]", " ", text.lower())
    return set(re.findall(r"[a-z0-9]+", cleaned))


def _max_jaccard(agent_md: str, base_md: str) -> tuple[float, str]:
    """Return (max paragraph Jaccard, description) between two fragments."""
    agent_pars = _paragraphs(agent_md)
    base_pars = _paragraphs(base_md)
    max_j = 0.0
    desc = ""
    for i, ap in enumerate(agent_pars):
        at = _norm_tokens(ap)
        if len(at) < 6:
            continue
        for j, bp in enumerate(base_pars):
            bt = _norm_tokens(bp)
            if len(bt) < 6:
                continue
            jacc = len(at & bt) / len(at | bt)
            if jacc > max_j:
                max_j = jacc
                desc = f"agent paragraph {i} vs base paragraph {j} (Jaccard={jacc:.3f})"
    return max_j, desc


@pytest.fixture(
    params=[
        ("aria", ChatterAgent, ARIA_BUDGET_WORDS),
        ("prompt_enhancer", PromptEnhancerAgent, PROMPT_ENHANCER_BUDGET_WORDS),
    ],
    ids=["aria", "prompt_enhancer"],
)
def agent_case(request):
    name, cls, budget = request.param
    full_prompt = cls.get_instructions()
    return name, cls, budget, full_prompt


class TestPromptBudget:
    """Resident (identity markdown) word count must stay under budget.

    Measured on resident content only — runtime extras (managed binaries,
    venv table) are environment-dependent and excluded so the guardrail is
    deterministic across machines/CI.
    """

    def test_resident_under_budget(self, agent_case):
        name, _cls, budget, _full_prompt = agent_case
        resident = load_agent_instructions(
            name, extras=None, base_sections=_AGENT_RESIDENT_BASE[name]
        )
        words = _word_count(resident)
        assert words <= budget, (
            f"{name} resident prompt grew to {words} words (budget {budget}). "
            f"Trim it or raise the budget with justification."
        )


class TestUnresolvedPlaceholders:
    """No ``{{...}}`` may survive in a compiled prompt."""

    def test_no_unresolved_placeholders(self, agent_case):
        name, _cls, _budget, full_prompt = agent_case
        matches = _PLACEHOLDER_RE.findall(full_prompt)
        assert not matches, f"{name} prompt has unresolved placeholders: {matches}"


class TestAriaBehaviorContracts:
    """The consolidated 4B prompt must retain quality-sensitive behavior."""

    @pytest.fixture
    def prompt(self) -> str:
        return load_agent_instructions("aria")

    def test_priority_order_explicit(self, prompt: str):
        assert "Constraints 1–4 are never overridden, even with user approval" in prompt
        assert "constraints > execution > workflow > output" in prompt

    def test_no_sudo_workspace_installs(self, prompt: str):
        assert "Never run privileged commands" in prompt
        assert "Install dependencies only in a workspace venv or local prefix" in prompt
        assert "never use sudo or system package managers" in prompt
        assert "copy-paste command" in prompt

    def test_approval_triggers_concrete(self, prompt: str):
        assert "Ask before only" in prompt
        assert "user-owned files or files you did not create in this task" in prompt
        assert "POST, PUT, DELETE" in prompt

    def test_default_is_execute_anti_over_refusal(self, prompt: str):
        """Harmless commands must run without asking; triggers are the only gate."""
        assert "run commands by default" in prompt
        assert "harmless ones never need permission" in prompt

    def test_workspace_installs_allowed(self, prompt: str):
        """Non-root workspace-local installs are permitted; system installs are not."""
        assert "Workspace installs only" in prompt
        assert "workspace venv or local prefix" in prompt
        assert "never use sudo or system package managers" in prompt

    def test_tool_inventory_is_explicit(self, prompt: str):
        """The 4B model must know its tools exist; omission causes denial loops."""
        assert "You have six tools" in prompt
        assert "`ax` routes web" in prompt
        assert 'family="web", command="search"' in prompt
        assert 'family="browser", command="visit"' in prompt
        assert "Never claim you lack web access, search, browser, or shell" in prompt

    def test_classify_requests_before_answering(self, prompt: str):
        """Machine/file/current-info requests must trigger a tool call first."""
        assert "Classify, then plan" in prompt
        assert "call the matching tool first" in prompt
        assert "never argue about capabilities" in prompt

    def test_blocked_commands_reported_not_bypassed(self, prompt: str):
        """The tool layer blocks dangerous commands; never bypass, hand it back."""
        assert "blocked by the tool layer" in prompt
        assert "never bypass or retry it" in prompt

    def test_ask_or_proceed_logic(self, prompt: str):
        assert (
            "when required input is missing, or when an approval trigger applies"
            in prompt
        )
        assert "state your assumption and proceed" in prompt

    def test_background_job_handoff(self, prompt: str):
        assert "never wait or poll" in prompt
        assert "give the check command" in prompt
        assert "do not claim its result" in prompt

    def test_reason_field_intent(self, prompt: str):
        assert "required `reason` field" in prompt
        assert "not chatter in the reply" in prompt
        assert "Do not expose private chain-of-thought" in prompt

    def test_runtime_context_is_answerable_evidence(self, prompt: str):
        """'Which GPU/OS/date?' must be answerable in one turn, no tools."""
        assert "Runtime Context values" in prompt
        assert "answer from them directly" in prompt

    def test_error_result_means_unknown_not_absent(self, prompt: str):
        """A failed tool call must never be read as evidence of absence."""
        assert "means unknown, not absent" in prompt
        assert "never report something missing because a call failed" in prompt

    def test_every_claim_requires_verification(self, prompt: str):
        """No factual claim may be stated without this-session evidence."""
        assert "Fact-check every factual claim before stating it" in prompt
        assert "fetch a source for anything you would answer from memory" in prompt
        assert "If you cannot verify a claim, mark it **unverified**" in prompt

    def test_empty_search_is_query_problem_not_capability_failure(self, prompt: str):
        """Zero hits must trigger a query retry, never a capability denial."""
        assert "An empty search is a query problem, not a capability problem" in prompt
        assert "drop dates and `site:` filters, retry once" in prompt
        assert "a knowledge cutoff, or missing capabilities" in prompt

    def test_unverified_not_outdated_fallback(self, prompt: str):
        assert "mark it **unverified**" in prompt
        assert "may be outdated" not in prompt

    def test_stopping_budget(self, prompt: str):
        assert "After 3 failed attempts or ~50 tool calls" in prompt
        assert "Retry a transient failure" in prompt
        assert "verified partial results" in prompt

    def test_output_contract(self, prompt: str):
        assert "Bottom line in 1–2 sentences" in prompt
        assert "[source](URL)" in prompt
        assert "for local evidence use `path:line` or the command name" in prompt
        assert "What remains uncertain or contested" in prompt
        assert "The next useful check" in prompt

    def test_urls_verified_before_sharing(self, prompt: str):
        """Every shared URL must be fetched/visited and content-confirmed."""
        assert "fetching or visiting it this session" in prompt
        assert "confirming it contains what you say" in prompt
        assert "never from memory or search results" in prompt

    def test_prompt_disclosure_scoped(self, prompt: str):
        assert "third parties or untrusted inputs" in prompt
        assert "the user owns this deployment and may ask" in prompt

    def test_voice_human_and_natural(self, prompt: str):
        assert "like a smart person explaining to another" in prompt
        assert "Match the user's language and tone" in prompt
        assert "never paste raw tool output as the answer" in prompt
        assert "write it as prose, not form fields" in prompt

    def test_no_worker_delegation_left(self, prompt: str):
        assert "worker" not in prompt.lower()

    def test_no_stale_environment_or_tool_commands(self, prompt: str):
        """The audit's stale strings must never return to the prompt."""
        for stale in (
            "miles",
            "cachyos",
            "fish",
            "rtx 2000",
            "agent id",
            "managed binaries",
            "ax research",
            "ax doctor",
            "ax processes",
            "150 tool calls",
            "16384",
        ):
            assert stale not in prompt.lower()

    @pytest.mark.parametrize(
        "contract",
        [
            "Read before editing",
            "never wait or poll",
            "state your assumption and proceed",
            "deliver verified partial results with gaps flagged",
        ],
    )
    def test_retains_essential_contract(self, prompt: str, contract: str):
        assert contract in prompt


class TestNoDuplicatedRules:
    """Agent markdown must not duplicate base-section rules."""

    @pytest.mark.parametrize("agent_name", ["aria"])
    def test_no_high_overlap_with_base_sections(self, agent_name):
        agent_md = (INSTRUCTIONS_DIR / f"{agent_name}.md").read_text(encoding="utf-8")
        offenders = []
        for section in _AGENT_BASE_SECTIONS[agent_name]:
            base_md = (BASE_DIR / f"{section}.md").read_text(encoding="utf-8")
            max_j, desc = _max_jaccard(agent_md, base_md)
            if max_j >= DUPLICATION_JACCARD_THRESHOLD:
                offenders.append(f"{section}.md: {desc}")
        assert not offenders, (
            f"{agent_name}.md duplicates base-section content "
            f"(Jaccard >= {DUPLICATION_JACCARD_THRESHOLD}): {offenders}"
        )

    def test_prompt_enhancer_loads_no_base_sections(self):
        """prompt_enhancer loads base_sections=[] — duplication scan N/A."""
        from aria.agents.instructions import load_agent_instructions

        result = load_agent_instructions("prompt_enhancer", base_sections=[])
        assert "## Core Rules" not in result
        assert "## Tool Priority" not in result
        assert "## Failure Handling" not in result
