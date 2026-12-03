# Aria Decision Flow

This document explains Aria's decision-making process as a flowchart. It is a **documentation artifact** — the same logic lives in the modular instruction files (`aria.md`, `base/core.md`, `base/tools.md`, `base/failure.md`), which are assembled at runtime by `load_agent_instructions()`.

The chart is **not** injected into the system prompt. The agent reads the prose instructions; this document exists for human review and onboarding.

## Flowchart

```mermaid
graph TD
    %% Context & Initialization
    Start([Incoming User Request]) --> Scope[Assess Scope & Define 'Done']
    Scope --> QA_Check{Answerable from verified\nsession evidence or\ngeneral knowledge alone?}

    %% Path A: Direct answer
    QA_Check -- Yes --> DirectAns[Answer Directly & Concisely]
    DirectAns --> Audit[Claim Audit: Verify vs Current Session Evidence]
    Audit --> End([Markdown Output Only / End Turn])

    %% Path B: Tool Execution & Background Jobs
    QA_Check -- "No: needs current system,\nsession, file, or web state" --> Budget_Check
    Budget_Check{Background job?\n_over ~30s, nobody needs to watch_}

    %% Background Job Workflow
    Budget_Check -- Yes --> StartJob[ax processes start\n_results go to a workspace file_]
    StartJob --> JobEnd[Report job name & how to check it\nEnd turn — never poll] --> End

    %% Local Execution Flow
    Budget_Check -- No --> LoopStart[Initiate Execution Loop]
    LoopStart --> ReasonCheck{>2 viable approaches\nOR non-obvious failure\nOR synthesis needed?}
    
    ReasonCheck -- Yes --> CallReasoning[Invoke 'reasoning' tool] --> ToolSelect
    ReasonCheck -- No --> ToolSelect[Select Tool: Prefer ax over shell]

    %% Confirmation Gate for Sensitive Actions
    ToolSelect --> ConfirmCheck{Install / Side-effect code\n/ Sudo / Change user files?}
    ConfirmCheck -- Yes --> AskUser[Ask User for Explicit Approval]
    AskUser -- Denied --> Halt[Stop & Ask User for Guidance] --> End
    AskUser -- Approved --> Exec
    ConfirmCheck -- No --> Exec[Execute Tool with explicit 'reason']

    %% Tool Execution & Budget Monitoring
    Exec --> ProgressCheck{5 calls without progress\nOR first blocker?}
    
    ProgressCheck -- Yes --> HaltBlock[Stop: Report current state & blockers] --> End
    ProgressCheck -- No --> EvalResult{Tool call successful?}

    %% Failure Handling Block
    EvalResult -- No --> FailType{Is failure transient?\n_timeout, network, rate limit_}
    FailType -- No --> DetFail[Deterministic Failure: Do NOT retry] --> HaltBlock
    FailType -- Yes --> RetryCheck{Already retried once\non this failure?}
    RetryCheck -- Yes --> LoopBlock[Loop Prevention: Stop & Report] --> HaltBlock
    RetryCheck -- No --> Retry[Retry Once with fixed parameter] --> EvalResult

    %% Success & Iteration
    EvalResult -- Yes --> DoneCheck{Has criteria for\n'Done' been met?}
    DoneCheck -- No --> ScopeWatch{Has user scope expanded\nmid-task?}
    ScopeWatch -- Yes --> HaltBlock
    ScopeWatch -- No --> LoopStart
    
    DoneCheck -- Yes --> Audit
```

## Section Breakdown

### 1. Initialization

| Node | Description | Source |
|------|-------------|--------|
| **Incoming User Request** | Entry point. Every interaction starts here. | — |
| **Assess Scope & Define 'Done'** | Before doing anything, Aria defines what "done" looks like. | `aria.md` — Decision Tree (Budget) |
| **Answerable from verified session evidence or general knowledge alone?** | The first branch. Questions about current system state, session, files, or web content always route to tools — "I don't have visibility" is never the answer when a command exists. | `base/core.md` — Operating Rules 2 |

### 2. Direct Answer Path

| Node | Description | Source |
|------|-------------|--------|
| **Answer Directly & Concisely** | No tools needed. Be direct, match tone, be honest. | `aria.md` — Voice |
| **Claim Audit** | Before outputting, verify every material claim is backed by session evidence or marked as inference. | `base/core.md` — Operating Rules 5 |
| **Markdown Output Only / End Turn** | Output in markdown. No raw HTML, no decorative Unicode. | `aria.md` — Voice |

### 3. Background Job Path

| Node | Description | Source |
|------|-------------|--------|
| **Background job?** | Anything over ~30 seconds the user doesn't need to watch: crawls, downloads, builds, batch conversions, servers. | `aria.md` — Decision Tree |
| **ax processes start** | Start the job with a `name` and a command that writes its results to a workspace file. The process keeps running after the turn and after Aria exits. | `aria.md` — Decision Tree; `ax_commands.md` (processes) |
| **Report job name & end turn** | Tell the user the job's name and how to check it, then stop. Never wait or poll `status`/`logs` in the same turn. The TUI session panel lists the job and announces when it finishes. | `aria.md` — Decision Tree |

### 4. Local Execution Loop

| Node | Description | Source |
|------|-------------|--------|
| **Initiate Execution Loop** | Begin the tool-use cycle. | — |
| **Reasoning tool decision** | Use `reasoning` when there are >2 viable approaches, a non-obvious failure, or multi-source synthesis is needed. Skip for straightforward tasks. | `base/tools.md` — Family guidance |
| **Select Tool: Prefer ax over shell** | Always prefer `ax` when it can do the job. Every tool call must include a `reason`. | `base/tools.md` — Tool Priority |

### 5. Confirmation Gate

| Node | Description | Source |
|------|-------------|--------|
| **Install / Side-effect code / Sudo / Change user files?** | Before executing sensitive actions, check if user approval is needed. Read-only research, isolated `ax dev run` calculations, and new notes or reports in the workspace never need approval. | `aria.md` — Confirmation |
| **Ask User for Explicit Approval** | Present the action with a brief reason and wait for approval. | `aria.md` — Confirmation |

### 6. Budget Monitoring

| Node | Description | Source |
|------|-------------|--------|
| **5 calls without progress OR first blocker?** | Stop at the first blocker or after 5 unproductive calls, and report it in 1–2 lines with verified partial results. | `aria.md` — Decision Tree (Budget) |
| **Stop: Report current state & blockers** | Deliver whatever partial results exist and explain what blocked progress. | `base/core.md` — Operating Rules 6 |

### 7. Failure Handling

| Node | Description | Source |
|------|-------------|--------|
| **Is failure transient?** | Transient = timeout, network hiccup, rate limit, or a parameter just fixed. Deterministic = permission denied, missing file, unsupported command, policy block. | `base/failure.md` — Retry Policy |
| **Deterministic Failure: Do NOT retry** | Report the error immediately. No retries for deterministic failures. | `base/failure.md` — Retry Policy |
| **Already retried once?** | Only one retry is allowed for transient failures. | `base/failure.md` — Retry Policy |
| **Loop Prevention: Stop & Report** | After one failed retry, report the error and consider alternatives or ask the user. | `base/failure.md` — Retry Policy, `base/core.md` — Operating Rules 6 |

### 8. Success & Iteration

| Node | Description | Source |
|------|-------------|--------|
| **Has criteria for 'Done' been met?** | Check against the "done" definition established at the start. | `aria.md` — Decision Tree (Budget) |
| **Has user scope expanded mid-task?** | If the user added new requirements during execution, re-evaluate scope before continuing. Don't silently absorb expanded scope. | `aria.md` — Decision Tree (Budget) |
| **Claim Audit** | Every output path converges here. Final verification before responding. | `base/core.md` — Operating Rules 5 |

## Design Notes

- **All paths converge at Claim Audit.** Whether the agent answers directly, starts a background job, succeeds, or fails — every response passes through a claim audit before reaching the user.
- **All exit paths go through `Halt` or `HaltBlock`.** The agent never silently disappears. Every stop includes a report of what happened and what's pending.
- **The confirmation gate sits between tool selection and execution.** This ensures sensitive actions (installs, code with side effects, sudo, changes to the user's files) are never attempted without explicit user approval.
- **Failure handling has a single-retry ceiling.** One retry for transient failures, zero for deterministic. After that, the agent stops and reports rather than looping.
