# AI Agent API

[![CI](https://github.com/NicolasCardenass/ai-agent-api/actions/workflows/ci.yml/badge.svg)](https://github.com/NicolasCardenass/ai-agent-api/actions/workflows/ci.yml)

> 🇧🇷 Resumo em português no [final deste arquivo](#resumo-em-português).

**An LLM agent behind a REST API.** Ask a question in plain language and the agent decides which
tools to use — calculator, notes, weather, currency conversion — calls them, reads the results and
answers. Every step (the model's reasoning request, each tool call and its result) is recorded and
streamed, so you can see exactly how an answer was produced.

![Playground](docs/playground.png)

*The playground running offline with the mock provider: fixed rules, not a language model
([what that means](#without-a-model-key)).*

## Highlights

- **Provider-agnostic agent loop.** The agent asks the model, runs the tools it requests
  (concurrently when there are several), feeds the results back and repeats until it has an
  answer or hits the step limit. OpenAI, Anthropic and an offline mock provider sit behind one
  interface, chosen with an environment variable.
- **Typed tools.** Each tool declares its arguments as a Pydantic model, which yields both the JSON
  Schema sent to the model and the validation of what the model sends back. Invalid arguments,
  timeouts and failures come back to the model as errors it can recover from.
- **Observable runs.** Every model call and tool call is a step with its duration and token usage,
  returned by `POST /agent/run`, streamed live by `POST /agent/stream` (Server-Sent Events) and
  stored for `GET /runs/{id}`.
- **Ready to deploy.** API keys with per-client data isolation and rate limiting, a Docker image
  that refuses to start in production without keys, and CI with a 95% coverage floor and a
  container smoke test.
- **Measured.** An evaluation script scores tool selection, arguments and answers on scripted
  scenarios, so models and prompts can be compared with numbers.

## Architecture

```mermaid
flowchart LR
    client([Client / playground]) -->|POST /agent/run · /agent/stream| api[FastAPI]
    api --> auth[API key + rate limit]
    auth --> agent[Agent loop]
    agent <-->|messages + tool specs| llm{{LLM provider<br/>OpenAI · Anthropic · mock}}
    agent -->|validated calls| registry[Tool registry]
    registry --> calc[calculator]
    registry --> notes[notes]
    registry --> weather[get_weather]
    registry --> fx[convert_currency]
    notes --> db[(SQLite)]
    weather -.-> meteo[Open-Meteo]
    fx -.-> frank[Frankfurter]
    agent -->|trace| runs[(Run history<br/>SQLite)]
```

| Tool               | What it does                                                         |
| ------------------ | -------------------------------------------------------------------- |
| `calculator`       | Exact arithmetic with a safe `ast`-based evaluator (no `eval`)       |
| `notes`            | Add, list, search and delete notes, private to each API key          |
| `get_weather`      | Current conditions and a daily forecast from Open-Meteo              |
| `convert_currency` | Latest or historical reference rates from Frankfurter, using Decimal |

## Tech stack

| Area      | Technologies                                         |
| --------- | ---------------------------------------------------- |
| API       | Python 3.12, FastAPI, Pydantic, Server-Sent Events   |
| LLMs      | OpenAI and Anthropic SDKs (tool calling), mock       |
| Storage   | SQLite                                               |
| Tooling   | uv, ruff, mypy (strict), pytest, Docker, GitHub Actions |

## Getting started

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create the virtual environment and install dependencies
uv run pytest           # run the tests
uv run ruff check .     # lint
uv run mypy             # type-check (strict)
```

Run the API (no model key needed, see [below](#without-a-model-key)):

```bash
cp .env.example .env
uv run uvicorn agent_api.main:app --reload
```

Open http://localhost:8000 for the **playground**: ask a question and watch each model call and
tool call stream in, with timings and token usage, or reopen a past run from the history.

Or ask the agent from the command line:

```bash
curl -s -X POST http://localhost:8000/agent/run \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is 15% of 1280?"}'
```

The response has the answer and every step that produced it (shortened, from the mock provider):

```json
{
  "run_id": "run_3f9c2a71b0de",
  "status": "completed",
  "answer": "15 / 100 * 1280 = 192.",
  "usage": { "input_tokens": 243, "output_tokens": 25 },
  "steps": [
    { "type": "model_step", "index": 1, "tool_calls": [{ "name": "calculator", "arguments": { "expression": "15 / 100 * 1280" } }] },
    { "type": "tool_step", "index": 2, "name": "calculator", "result": { "ok": true, "output": { "result": 192 } } },
    { "type": "model_step", "index": 3, "text": "15 / 100 * 1280 = 192." }
  ]
}
```

### Without a model key

By default the API uses the **mock provider, which is not an AI model**. It is a handful of
regular expressions that recognise simple requests and call at most one tool per question, so
you can try the API without an account and the tests are repeatable.

- **What it understands:** arithmetic and percentages ("What is 15% of 1280?", "Quanto é 15% de
  1280?"), adding or subtracting days ("2024-12-22 minus 5 days"), "weather in Lisbon", "250 USD to
  BRL" and "remember that…" / "list my notes". Anything else gets a message saying so. Weather and
  currency need internet access, because those tools call the real services.
- **What is real:** everything around the model, such as the agent loop, tool validation and
  execution, streaming, run history, API keys and rate limits. Its token counts are estimates.
- **What you won't see:** a model reasoning, choosing between tools, combining several in one
  answer or holding a conversation. For that, set a provider and its key in `.env`:

```bash
AGENT_API_LLM_PROVIDER=openai        # or anthropic, with AGENT_API_ANTHROPIC_API_KEY
AGENT_API_OPENAI_API_KEY=sk-...
```

### Streaming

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
Total tokens:            2961
Median duration:         3 ms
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

**AI Agent API** é uma API REST com um agente de LLM. Você faz uma pergunta em linguagem natural e o
agente decide quais ferramentas usar (calculadora, notas, clima e conversão de moedas), executa cada
uma, lê os resultados e responde.

- **Ciclo do agente independente de fornecedor:** funciona com OpenAI, Anthropic ou um modelo
  "mock" offline, trocando só uma variável de ambiente.
- **Ferramentas tipadas:** os argumentos de cada ferramenta são um modelo Pydantic, que gera o
  JSON Schema enviado ao LLM e valida o que ele devolve; erros viram mensagens para o modelo
  corrigir, não exceções.
- **Execuções observáveis:** cada passo (chamada ao modelo ou a uma ferramenta) tem duração e uso
  de tokens, é transmitido ao vivo via Server-Sent Events e fica salvo no histórico.
- **Pronto para produção:** chaves de API com isolamento de dados por cliente, limite de
  requisições, imagem Docker e CI com cobertura mínima de 95%.
- **Avaliação:** um script mede a precisão na escolha de ferramentas em cenários definidos, para
  comparar modelos com números.

Para testar: `uv sync`, `uv run uvicorn agent_api.main:app` e abra http://localhost:8000. Sem chave
de um fornecedor, quem responde é o "mock", que **não é um modelo de IA**: são regras fixas que
reconhecem pedidos simples, como "Quanto é 15% de 1280?", e chamam no máximo uma ferramenta por
pergunta. Para ver um LLM decidindo, configure OpenAI ou Anthropic no `.env`.
