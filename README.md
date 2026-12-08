# AI Agent API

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

Ask the agent something:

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

Open http://localhost:8000/docs for the interactive API documentation. Settings are read from
environment variables prefixed with `AGENT_API_` (see [`.env.example`](./.env.example)).

## License

[MIT](./LICENSE) © Nicolas Cardenas

---

## Resumo em português

**AI Agent API** é uma API REST com um agente de LLM: você faz uma pergunta em linguagem natural e o
agente decide quais ferramentas usar (calculadora, notas, clima, conversão de moedas), chama cada uma,
lê os resultados e responde. Cada passo fica registrado e pode ser acompanhado em tempo real via
streaming. Projeto em desenvolvimento; o progresso está no [roadmap](./ROADMAP.md).
