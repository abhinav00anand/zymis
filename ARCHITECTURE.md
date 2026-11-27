# 🏛️ Zymis Architecture Specification

## Overview

Zymis is an autonomous, headless, CLI-first software engineering agent system designed around **One Direct Lane** execution, **Upstream Viento Mesh** connectivity, **Modular Model Constitutions**, and a **39-Tool Native Execution Layer**.

```mermaid
graph TD
    User([CLI / Task Input]) --> CLI[Headless CLI: apps/cli/main.py]
    CLI --> Router[Viento Provider Router: aiswarm/llm/]
    
    subgraph Direct Lane Execution Engine
        ConstMgr[Constitution Manager: aiswarm/constitution/]
        ToolReg[Tool Registry - 39 Native Tools: aiswarm/tools/]
        AgentCore[Direct Agent Core: BaseAgent / CoderAgent]
    end
    
    CLI --> AgentCore
    ConstMgr -->|Inject Domain Rules & Safety Loops| AgentCore
    AgentCore -->|Execute| ToolReg
    
    subgraph 39 Native Tool Primitives
        CI[Code Intelligence: AST, Symbols, Outline, Lints]
        GitTools[Git & Safety: Checkpoints, Blame, Diff, Syntax]
        Browser[Web & Browser: Headless Emulation, Screenshots, Logs]
        Proc[Background Processes: Dev Servers, Logs, Kill]
        Orch[Orchestration & Memory: Todos, Memory, Notes, Subagents]
        Sandbox[Sandboxed Execution: Python Sandbox, Vision]
    end
    
    ToolReg --> CI
    ToolReg --> GitTools
    ToolReg --> Browser
    ToolReg --> Proc
    ToolReg --> Orch
    ToolReg --> Sandbox
    
    subgraph Upstream Viento Mesh Network
        VClient[AsyncVientoClient]
        P2P[P2P Mesh: X-Viento-Mesh-Routing: p2p]
        Fallbacks[OpenAI Fallback Path]
    end
    
    Router --> VClient
    VClient --> P2P
    VClient -.->|On Anomaly| Fallbacks
    
    subgraph Production Delegation
        Orch -->|Authorized via --production| Subagents[Isolated Subagents]
        Subagents --> LegacyRubrics[aiswarm/legacy/ Domain Rubrics]
    end
```

---

## 1. Direct Lane Execution Architecture

Unlike legacy frameworks that require multi-stage committee voting for minor edits, Zymis defaults to **One Direct Lane**:
- **Zero Delays**: Immediate AST analysis, file editing, and test execution without committee stalling.
- **Edit Safety Loop**: Every file modification is immediately validated via in-process syntax checks (`validate_syntax`) and diagnostics (`read_lints`).
- **Workspace Confinement**: All tool calls resolve through `WorkspaceSecurityPolicy`, preventing path traversal, secret file leaks, and unauthorized process spawning.

---

## 2. Multi-Domain Model Awareness Constitutions

The `ConstitutionManager` (`aiswarm/constitution/`) dynamically detects task intent and injects domain-specific rules:

1. **Operational Workflow (`OPS`)**:
   - `OPS-01-NAVIGATION-HIERARCHY`: Prefer `get_file_outline` or `codebase_search` over `read_file`. Use `go_to_definition` and `find_references` instead of `grep_search`.
   - `OPS-02-EDIT-SAFETY-LOOP`: Create recovery checkpoints (`create_checkpoint`) before multi-file edits. Run `validate_syntax` or `read_lints` after every modification.
   - `OPS-03-SERVER-HYGIENE`: Launch dev servers in the background with `start_background_process`, monitor with `read_process_logs`, clean up with `kill_process`.
   - `OPS-04-BROWSER-VERIFICATION`: Verify UI work via `browser_navigate`, `read_console_logs`, and `take_screenshot`.
2. **Website Generation (`WEB`)**:
   - `WEB-01-DISTINCT-IDENTITY`: Mandatory bespoke visual design language; zero generic/cookie-cutter templates.
   - `WEB-02-ACCESSIBLE-RESPONSIVE`: WCAG AA standards, semantic HTML, multi-viewport responsiveness.
   - `WEB-03-PRODUCTION-PERFORMANCE`: Zero layout shift, optimized assets.
   - `WEB-04-RICH-INTERACTIONS`: Tactile micro-interactions and state feedback.
3. **Core Engineering (`ENG`)**:
   - `ENG-01-MINIMAL-DIFFS`: Minimal, surgical edits.
   - `ENG-02-VERIFY-BEFORE-DONE`: Verification through real test/build execution before claiming completion.
   - `ENG-03-ZERO-STUBS-OR-MOCKS`: Zero `TODO`, `FIXME`, or dummy `pass` placeholders in production code.
4. **Security & Hardening (`SEC`)**:
   - `SEC-01-ZERO-SECRET-LEAKS`: Automated secret scrubbing across logs and outputs.
   - `SEC-02-WORKSPACE-CONFINEMENT`: Strict workspace root path confinement.
   - `SEC-03-SAFE-SUBPROCESS-EXECUTION`: Sandboxed subprocesses with allowlists and timeouts.

---

## 3. Viento Mesh Layer

Zymis interfaces directly with `viento` (`aiswarm/llm/viento.py`):
- Native transport using `AsyncVientoClient` with `X-Viento-Node-Id` and `X-Viento-Mesh-Routing: p2p`.
- Automatic fallback to OpenAI-compatible endpoints on network or transport degradation.
- Zero references to legacy Zephyr infrastructure.

---

## 4. Production Delegation & Legacy Archive

- When tasks require heavy subagent delegation, passing `--production` (`-production`) enables the `spawn_subagent` tool.
- The original 8-critic consensus committee and Host routers are preserved in `aiswarm/legacy/` for subagent access to specialized rubrics.\n