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
    P -->|plan + selected source chunks| M[Main Agent]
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
- **Knowledge:** each invocation starts with an automatic vector search of
  the focused question. Only this agent sees the function tool
  `knowledge_search(query)`, which can refine the retrieval. It sees complete
  chunks with ID, metadata, source and distance. Its structured output selects
  host-issued tokens; an output validator rejects unknown or duplicate tokens.
  Python resolves those tokens to the actual original chunks, never to an
  LLM-written summary.
- **Main:** receives the question, optional plan and the planner's validated
  source chunks. The sole function tool
  `request_additional_knowledge(question)` delegates to the same Knowledge Agent
  with a **fresh** search state. It is not a direct Chroma lookup.
  The main agent writes the final answer.
- **Limits:** planning and main share a per-question reentry budget (default
  five, reserving one for main when possible). Duplicate normalized questions
  do not consume additional retrieval budget. Each Knowledge run does one
  initial search and at most four further searches by default. Function tools
  disappear when their budget runs out; the Python code also checks each call.
  Pydantic AI limits model requests per run. Knowledge candidate context is
  bounded to 90,000 serialized characters, with full chunks only (no truncation).
- **Pydantic AI:** three `Agent` instances, typed output models, dependency
  injection with `RunContext`, `@agent.tool`, dynamic tool preparation,
  `@agent.output_validator` and nested `Agent.run` calls. There is no custom LLM
  tool-call loop. Chroma and explicit query embeddings are ordinary Python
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

- `[model]`: name, OpenAI-compatible chat-completions base URL (including
  OpenRouter, LiteLLM, Ollama with `/v1`), and the environment variable holding
  the API key. Delete the `api_key_env` setting for a local unauthenticated
  endpoint. The model must support function calling and structured tool outputs.
  Optionally choose different models for planning and knowledge at the same endpoint.
  `LLM_MODEL` and `LLM_BASE_URL` override the chat model and URL if set.
- `[knowledge.vector]`: configure an **existing** Chroma PersistentClient
  database directory and collection (not an SQLite file), plus the identical
  embedding provider/model/base URL used for indexing. Paths are relative to the
  configuration file. Use `provider = "ollama"` with the Ollama server root
  (no `/v1`), or `provider = "openai"` with an embeddings-compatible API base
  URL (typically ending in `/v1`). The query embedding is supplied explicitly to
  Chroma; no implicit embedding model download. If present, the collection
  metadata fields `cli_agent_embedding_provider`, `cli_agent_embedding_model`,
  `cli_agent_embedding_endpoint` must match the configured values. See
  [cli-agent's Chroma configuration](https://github.com/sHuewe/cli-agent/blob/main/docs/knowledge-vector.md).
  The collection must include stored chunk documents, not just embeddings.
  A matching vector dimension alone does not establish embedding compatibility.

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
real temporary Chroma and both embedding request formats (mocked HTTP).

Tested with Python 3.12, pydantic-ai-slim 1.107.12 and ChromaDB 1.5.9.
The external chat/embedding endpoints must be tested separately.

## Deliberate differences / limitations

- One question per invocation, no chat session/history, UI, MCP, A2A,
  filesystem, shell, skills, evidence-state API, approvals or admin policy.
- Planning output and knowledge selection are native Pydantic structured outputs;
  no cli-agent evidence objects, exact schema, or production tracing.
- Only a local persistent Chroma collection and explicit external embedding
  endpoints are supported. Data passed to the configured model endpoint includes
  the question and retrieved source content. Only use endpoints you trust.
- Retrieval failures yield an explicit error status (rather than a false
  "not found"); there is no production retry/failover policy.
- Candidate selection and coverage still depend on the LLM, and final citation
  text is not validated. Source selection IDs are validated by Python.
