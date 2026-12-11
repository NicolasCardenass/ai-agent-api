# AI Agent API

[![CI](https://github.com/NicolasCardenass/ai-agent-api/actions/workflows/ci.yml/badge.svg)](https://github.com/NicolasCardenass/ai-agent-api/actions/workflows/ci.yml)

> 🇧🇷 Resumo em português no [final deste arquivo](#resumo-em-português).

**An LLM agent behind a REST API.** Ask a question in plain language and the agent decides which
tools to use — calculator, notes, weather, currency conversion — calls them, reads the results and
answers. Every step (the model's reasoning request, each tool call and its result) is recorded and
streamed, so you can see exactly how an answer was produced.

> 🚧 Work in progress — see the [roadmap](./ROADMAP.md).

## Planned features

- Tool calling with **OpenAI**, **Anthropic** or a scripted **mock** provider (no API key needed).
- Tools with typed arguments: their JSON Schema is generated from Python type hints.
- An agent loop with a step limit, where tool errors become observations instead of crashes.
- `POST /agent/run` for a complete trace and Server-Sent Events to stream each step live.
- Run history, API key authentication and rate limiting.

## Tech stack

| Area      | Technologies                         |
| --------- | ------------------------------------ |
| API       | Python 3.12, FastAPI, Pydantic       |
| LLMs      | OpenAI and Anthropic SDKs, mock      |
| Storage   | SQLite                               |
| Tooling   | uv, ruff, mypy (strict), pytest      |

## Getting started

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create the virtual environment and install dependencies
uv run pytest           # run the tests
uv run ruff check .     # lint
uv run mypy             # type-check (strict)
```

Run the API (the mock provider works without any API key):

```bash
cp .env.example .env
uv run uvicorn agent_api.main:app --reload
```

Open http://localhost:8000 for the **playground**: ask a question and watch each model call and
tool call stream in, with timings and token usage, or reopen a past run from the history.

![Playground](docs/playground.png)

Or ask the agent from the command line:

```bash
curl -s -X POST http://localhost:8000/agent/run \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is 15% of 1280?"}'
```

The response has the answer and every step that produced it:

```json
{
  "run_id": "run_3f9c2a71b0de",
  "status": "completed",
  "answer": "15% of 1280 = 192.",
  "usage": { "input_tokens": 412, "output_tokens": 38 },
  "steps": [
    { "type": "model_step", "index": 1, "tool_calls": [{ "name": "calculator", "arguments": { "expression": "1280 * 0.15" } }] },
    { "type": "tool_step", "index": 2, "name": "calculator", "result": { "ok": true, "output": { "result": 192 } } },
    { "type": "model_step", "index": 3, "text": "15% of 1280 = 192." }
  ]
}
```

To watch the agent work in real time, use the streaming endpoint. It sends
[Server-Sent Events](https://developer.mozilla.org/docs/Web/API/Server-sent_events) as each step
finishes:

```bash
curl -N -X POST http://localhost:8000/agent/stream \
  -H 'Content-Type: application/json' \
  -d '{"question": "Convert 250 USD to BRL"}'
```

```text
event: run_started
data: {"type": "run_started", "run_id": "run_8d0e…", "provider": "mock", "tools": ["calculator", …]}

event: model_step
data: {"type": "model_step", "index": 1, "tool_calls": [{"name": "convert_currency", …}]}

event: tool_step
data: {"type": "tool_step", "index": 2, "name": "convert_currency", "result": {"ok": true, …}}

event: run_finished
data: {"type": "run_finished", "status": "completed", "answer": "250 USD is …"}
```

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Agent
    participant L as LLM
    participant T as Tools
    C->>A: POST /agent/stream
    A-->>C: run_started
    loop until the model answers (max. steps)
        A->>L: conversation + tool schemas
        L-->>A: text and/or tool calls
        A-->>C: model_step
        par each tool call
            A->>T: validated arguments
            T-->>A: result or error
        end
        A-->>C: tool_step (one per call)
    end
    A-->>C: run_finished (answer, token usage)
```

Every run is saved with its full trace. `GET /runs` lists past runs (newest first, paginated) and
`GET /runs/{run_id}` returns one with all its steps, which helps when debugging why the agent gave
a particular answer.

### Authentication and limits

Set `AGENT_API_API_KEYS` to a JSON object of client names and keys, e.g.
`{"web": "k_3c9…", "cli": "k_81a…"}`, and send the key in the `X-API-Key` header (or as a
`Bearer` token). Each client only sees its own runs and notes, and agent runs are rate limited
per client (`AGENT_API_RATE_LIMIT_PER_MINUTE`, 20 by default). Over the limit the API answers
`429` with a `Retry-After` header. Without keys, authentication is off for local development;
in production (`AGENT_API_ENVIRONMENT=production`) the API refuses to start without them.

Open http://localhost:8000/docs for the interactive API documentation. Settings are read from
environment variables prefixed with `AGENT_API_` (see [`.env.example`](./.env.example)).

## Evaluation

`evals/scenarios.json` holds questions with the tools the agent should call, the arguments they
need and text the answer must contain. The evaluation runs every scenario through the real agent
with offline tools (fixed weather and exchange-rate data, a temporary notes database), so results
change only with the model:

```bash
uv run python -m agent_api.evaluation                          # mock provider
AGENT_API_LLM_PROVIDER=openai AGENT_API_OPENAI_API_KEY=sk-... \
  uv run python -m agent_api.evaluation --output report.json   # a real model
```

It reports tool-selection, argument and answer accuracy, model calls per question, tokens and
latency. The rule-based mock provider sets the baseline, and its misses (word problems,
paraphrased requests, general knowledge) are exactly what a real LLM is for:

```text
Provider: mock · 12 scenarios

scenario             tools  args   answer  called
math-percent         ✓      ✓      ✓       calculator
math-expression      ✓      ✓      ✓       calculator
math-sqrt            ✓      ✓      ✓       calculator
math-words           ✗      ✓      ✗       —
weather-city         ✓      ✓      ✓       get_weather
weather-country      ✗      ✓      ✗       —
currency-basic       ✓      ✓      ✓       convert_currency
currency-words       ✗      ✗      ✓       —
notes-add            ✓      ✓      ✓       notes
notes-list           ✓      ✓      ✓       notes
no-tool-greeting     ✓      ✓      ✓       —
no-tool-fact         ✓      ✓      ✗       —

Tool selection accuracy: 75%
Argument accuracy:       92%
Answer accuracy:         75%
Pass rate:               67%
Mean model calls:        1.58
Total tokens:            2921
Median duration:         2 ms
```

## Docker

```bash
cp .env.example .env   # set AGENT_API_API_KEYS and, optionally, an LLM provider and key
docker compose up --build
```

The image is a two-stage build: uv installs the locked dependencies into a virtual environment, and
the runtime stage copies only that environment into a slim Python image that runs as a non-root
user. Notes and run history live in the `/data` volume, and a health check polls `/health`. The
container runs in production mode, so it won't start without API keys.

## License

[MIT](./LICENSE) © Nicolas Cardenas

---

## Resumo em português

**AI Agent API** é uma API REST com um agente de LLM: você faz uma pergunta em linguagem natural e o
agente decide quais ferramentas usar (calculadora, notas, clima, conversão de moedas), chama cada uma,
lê os resultados e responde. Cada passo fica registrado e pode ser acompanhado em tempo real via
streaming. Projeto em desenvolvimento; o progresso está no [roadmap](./ROADMAP.md).
