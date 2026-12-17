# Planning + Knowledge + Main Agent (ChromaDB)

First Pydantic AI experiment: reproduce the adaptive planning and Chroma knowledge
workflow of [cli-agent](https://github.com/sHuewe/cli-agent), without depending on
cli-agent itself. The focus is agent orchestration and knowledge selection, not
implementing a complete production agent.

## Flow

```mermaid
flowchart TD
    U[User question] --> P[Planning Agent]
    P -->|request_additional_knowledge| K[Knowledge Agent]
    K -->|automatic initial search + optional knowledge_search| C[(ChromaDB)]
    C -->|ranked original chunks| K
    K -->|validated selection and coverage| P
    P -->|write_plan| S[(Harness InMemoryPlanStore)]
    S <-->|native plan tools| M[Main Agent]
    P -->|selected source chunks| M
    M -->|optional request_additional_knowledge| K2[New Knowledge Agent run]
    K2 -->|initial + optional follow-up searches| C
    C -->|ranked chunks| K2
    K2 -->|validated source chunks| M
    M --> A[Answer with chunk IDs]
```

- **Planning:** understand the current task and prepare a structured plan (or
  no explicit plan for a simple question). The planner can ask focused domain
  questions of the Knowledge Agent. It neither executes the task nor provides
  the final answer. Like current cli-agent adaptive planning, no broad
  automatic retrieval of the entire user request is required beforehand.
  The planner writes its steps using the native Harness `write_plan` tool. All
  initial steps must be pending; the planning phase must not perform execution.
- **Knowledge:** each invocation starts with an automatic vector search of
  the focused question. Only this agent sees the function tool
  `knowledge_search(query)`, which can refine the retrieval. It sees complete
  chunks with ID, metadata, source and distance. Its structured output selects
  host-issued tokens; an output validator rejects unknown or duplicate tokens.
  Python resolves those tokens to the actual original chunks, never to an
  LLM-written summary.
- **Main:** receives the question, optional plan and the planner's validated
  source chunks. The custom function tool
  `request_additional_knowledge(question)` delegates to the same Knowledge Agent
  with a **fresh** search state. It is not a direct Chroma lookup. If planning is
  enabled, main also gets the six native Harness plan-management tools. It can
  update the checklist as it works and adapt the plan to newly retrieved facts.
  The main agent writes the final answer.
- **Plan handoff:** one fresh native `InMemoryPlanStore` per user question is
  resolved by `Planning(store_resolver=...)` in both runs. Harness automatically
  exposes the existing plan to main; the planner's full message history is not
  forwarded and the plan is not duplicated in the application-generated
  knowledge handoff. No custom plan schema, store or CRUD tools are used.
  The store is discarded after the turn; no disk persistence is needed.
  See [Planning](https://pydantic.dev/docs/ai/harness/planning/).
- **Limits:** planning and main share a per-question reentry budget (default
  five, reserving one for main when possible). Duplicate normalized questions
  do not consume additional retrieval budget. Planning also respects
  `max_planning_tool_calls`, including native `write_plan` calls and attempted
  duplicate reentry calls (duplicates still do not consume the shared Knowledge
  budget). When the planning tool budget runs out, tools are removed; the
  capability hook also rejects further writes inside a tool-call batch.
  The initial plan is bounded to 16 pending steps of at most 320 characters.
  Each Knowledge run does one
  initial search and at most four further searches by default. Function tools
  disappear when their budget runs out; the Python code also checks each call.
  Pydantic AI limits model requests per run; the main phase has a separate
  request allowance (shared reentry limit + 50 when planning is enabled, + 5 otherwise)
  to accommodate native progress updates. Knowledge candidate context is
  bounded to 90,000 serialized characters, with full chunks only (no truncation).
- **Pydantic AI:** three `Agent` instances, typed output models, dependency
  injection with `RunContext`, `@agent.tool`, dynamic tool preparation,
  `@agent.output_validator`, native Harness `Planning` and nested `Agent.run`
  calls. There is no custom LLM tool-call loop. Chroma and explicit query embeddings are ordinary Python
  integrations. See the [Pydantic AI agent delegation docs](https://ai.pydantic.dev/multi-agent-applications/).

## Setup

Python 3.12 recommended. From the repository root:

```sh
cd planning_rag_agent
python -m venv .venv
```

Activate on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item config.example.toml config.toml
$env:LLM_API_KEY = "your-key"
```

On Linux/macOS:

```sh
source .venv/bin/activate
cp config.example.toml config.toml
export LLM_API_KEY="your-key"
```

Install and adjust `config.toml`:

```sh
python -m pip install -r requirements.txt
```

### Copy configuration from cli-agent

The `[model]`, `[knowledge.vector]` (Chroma backend) and `[agent]` sections
use the same TOML spelling as cli-agent; you can paste the relevant sections
unchanged. See [config.example.toml](config.example.toml). Relative database
paths still resolve relative to the configuration file: if you copy the file
to a different directory, make the database path absolute or adjust it.

| Section | Supported settings |
| --- | --- |
| `[model]` | `provider`, `model`, `base_url`, `api_key_env`, `timeout`, `headers` |
| `[knowledge.vector]` | `backend = "chroma"`, `database`, `collection`, `provider`, `model`, `base_url`, `api_key_env`, `search_limit`, `required` |
| `[agent]` | `planning_enabled`, `max_planning_tool_calls`, `max_additional_knowledge_calls` |

- Chat: use `provider = "openai"` for OpenRouter, LiteLLM and other OpenAI-compatible
  endpoints. For `provider = "ollama"` use the same server root as cli-agent;
  Pydantic AI's Ollama model uses the OpenAI-compatible API, so the experiment
  appends `/v1` to the URL if necessary. This differs from cli-agent's native
  Ollama chat API. Delete `api_key_env` for an unauthenticated endpoint.
  Static Authorization headers are rejected. The model must support function
  calling and structured tool outputs. `LLM_MODEL` and `LLM_BASE_URL` override
  the chat model and URL if set.
- Embeddings: use the same embedding provider, model and base URL as the existing
  collection. For Ollama use the server root without `/v1`; for OpenAI-compatible
  embeddings use the API base URL (typically ending in `/v1`). Query embeddings
  are supplied explicitly to Chroma, without an implicit model download.
  If present, the collection metadata fields `cli_agent_embedding_provider`,
  `cli_agent_embedding_model`, `cli_agent_embedding_endpoint` must match.
  A matching vector dimension alone does not establish embedding compatibility.
  Chroma is the only supported backend; an explicit SQLite/OKF configuration
  is rejected instead of silently querying a different backend.
- `required = true` aborts when opening or querying the Knowledge backend fails;
  with `false`, the experiment continues without Knowledge if it is unavailable
  at startup or a retrieval run fails. A runtime failure is reported as an error,
  not as missing evidence.
- `planning_enabled = true` (the experiment's default) performs adaptive planning.
  With `false`, the original user request starts a Knowledge phase before main,
  without consuming the additional Knowledge call budget, as in cli-agent.
  Both call limits accept zero; zero reentry calls still allows the initial
  Knowledge phase with planning disabled. Disabling planning also removes every
  Harness plan tool from main.
- `model.context_length` is accepted but not enforced; configure the context
  window on the model server. Pydantic AI still enforces the experiment's model
  request limits. Other cli-agent-only options (e.g. `agent.system_prompt`,
  `timezone`, `evidence_enabled`, `evidence_validation_enabled`, `sub_runs_enabled`,
  `mcp_tool_timeout`) are not implemented and produce a warning if present.
  Unrelated top-level sections (e.g. MCP, skills, UI) are ignored. No admin policy
  is imported; this is intentionally a small independent experiment.

Experiment-specific settings are isolated in the optional `[experiment]` table:
`planning_model`, `knowledge_model` (same endpoint as the main model),
`max_knowledge_searches`, and `embedding_timeout`.
Do not copy this table back into cli-agent. The earlier experimental spellings
`model.name`, `model.timeout_seconds`, and inline experiment-specific settings
are still accepted for existing configurations.

### Use an existing collection

Set `database`, `collection` and embedding settings to the same values used
by the cli-agent Chroma test. The agent will not create, index or mutate it.
It is read-only at the application API level, **not** a physical read-only
Chroma connection. Use a stable externally maintained database snapshot; do not
write to it concurrently.

### Or create a tiny demo collection

If using the example embedding configuration, start Ollama and make the model
available locally:

```sh
ollama pull embeddinggemma
python seed_demo.py
```

This separate operator command embeds four short fictional Northstar application
documentation chunks and creates a fresh persistent Chroma DB. It refuses to use
an existing directory and is never registered as an LLM tool. If the demo index
already exists, just skip this step. No real private document is included.

### Run

```sh
python main.py "Wie konfiguriere ich OIDC in Northstar und rotiere das Client Secret?"
python main.py --json "Wie stelle ich Northstar aus einem Backup wieder her?"
```

Use `--config path/to/config.toml` with either command if needed.
Logging of phase starts/ends and search counts goes to stderr. Normally only the
final answer goes to stdout; `--json` produces machine-readable plan, answer
and knowledge runs with selected original chunks, open questions, coverage,
statuses, and search counts. Useful for comparing with cli-agent outputs.

The JSON plan schema changed with the Harness migration: `initial_plan` is the
snapshot at the end of preparation and `plan` is the final snapshot after main.
Each is a list of native Harness `PlanItem` objects (step ID, content, status,
etc.), or null if no plan exists. Previously `plan` held a custom goal/steps
object without execution status. Update any consumer of that old JSON schema.

Whether the planner/main actually call Knowledge, and what they ask, is decided
by the LLM. A question with all relevant knowledge already available to main
might not trigger main-phase reentry; this is expected.

## Files

- `agents.py`: agent definitions, typed phase outputs, state, delegation,
  validation and planning-to-main handoff.
- `vector_store.py`: read-only retrieval adapter and Ollama/OpenAI embeddings.
- `config.py` / `config.example.toml`: typed configuration.
- `main.py`: one-shot CLI runner (also usable as async Python API).
- `seed_demo.py`: explicitly invoked demo index creation.
- `tests/`: tests with Pydantic AI FunctionModel and temporary real Chroma.

## Offline tests (no LLM or Ollama required)

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover planning-to-main original chunk handoff, main-phase delegation,
shared call budget, additional semantic searches, duplicate questions, model
selection retries, simple tasks without retrieval, failed retrieval,
real temporary Chroma, copied cli-agent TOML sections, without-planning initial
retrieval, optional versus required knowledge, separate experiment settings,
and the actual Pydantic AI chat request paths and both embedding request
formats (mocked HTTP). Native Harness planning tests additionally cover shared
plan-store handoff to main, status updates, per-turn isolation, initial pending
step validation, and budget enforcement including batched tool calls.

Tested with Python 3.12, pydantic-ai-slim 2.82.0, pydantic-ai-harness 0.82.0
and ChromaDB 1.5.9. Harness requires the matching 2.x core, so reinstall
`requirements.txt` if you already used the 1.x version of the experiment.
The automatic Pydantic AI version check and startup banner are disabled by
default for this experiment. The external chat/embedding endpoints must be
tested separately.

## Deliberate differences / limitations

- One question per invocation, no chat session/history, UI, MCP, A2A,
  filesystem, shell, skills, evidence-state API, approvals or admin policy.
- Plan management comes from Pydantic AI Harness, with a different plan schema
  and tool names from cli-agent. Knowledge selection uses native Pydantic
  structured outputs. There are no cli-agent evidence objects or production tracing.
  The Harness is still version 0.x; both it and the matching core are pinned.
- Only a local persistent Chroma collection and explicit external embedding
  endpoints are supported. Data passed to the configured model endpoint includes
  the question and retrieved source content. Only use endpoints you trust.
- Retrieval failures abort when Knowledge is required and otherwise disable it
  with an explicit error status (rather than a false "not found"); there is no
  production retry/failover policy.
- Candidate selection and coverage still depend on the LLM, and final citation
  text is not validated. Source selection IDs are validated by Python.
