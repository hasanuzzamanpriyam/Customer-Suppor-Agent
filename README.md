# Customer Suppor Agent

A customer support agent that answers questions from a company's help docs, looks up order and ticket status, and hands the conversation to a human when it isn't confident.

Built with **LangGraph**, **FastAPI**, **ChromaDB**, **Postgres** and **OpenAI**, managed with **uv**.

## How it works

```mermaid
flowchart LR
    Customer(["Customer"]) --> UI
    Agent(["Human agent"]) --> UI
    UI["Streamlit test UI<br/>frontend/app.py"] -->|"HTTP + JSON"| API["FastAPI<br/>app/main.py"]
    API -->|"invoke / resume<br/>by thread_id"| Graph["LangGraph agent<br/>app/graph.py"]
    Graph -->|"classify, embed query, answer"| OpenAI["OpenAI API<br/>gpt-6-luna<br/>text-embedding-3-small"]
    Graph -->|"rerank top 20"| Rerank["OpenRouter rerank API<br/>nemotron-3.5-rerank-8b:free"]
    Ingest["scripts/ingest.py"] -->|"embed chunks"| OpenAI
    Ingest -->|"add chunks + vectors"| Chroma[("ChromaDB<br/>chroma_data/")]
    Graph -->|"nearest 20 chunks"| Chroma
    subgraph PG["Postgres in Docker"]
        Orders[("orders, tickets")]
        Checkpoints[("checkpoints")]
        Handoffs[("handoffs")]
    end
    Graph -->|"SQL lookup"| Orders
    Graph <-->|"save / load state"| Checkpoints
    API -->|"record / resolve"| Handoffs
```

Every message is classified into one of four intents:

| Intent | What happens |
| --- | --- |
| `faq` | Search the help docs in Chroma, rerank the top 20 to 4, answer from them. If the best score is below `RERANK_THRESHOLD`, hand off to a human instead. |
| `order_status` | Look the order up in Postgres and reply from the row. |
| `ticket_status` | Look the ticket up in Postgres and reply from the row. |
| `human` | Pause the conversation with `interrupt()` until a human agent replies. |

Conversations are saved in Postgres after every step, keyed by `thread_id`, so they survive restarts and can wait for a human as long as needed.

## Quick start

You need [uv](https://docs.astral.sh/uv/), Docker, an OpenAI API key and an [OpenRouter](https://openrouter.ai) API key (free).

```bash
# 1. Install dependencies (uv also installs Python 3.12 if needed)
uv sync

# 2. Add your keys
cp .env.example .env        # then edit .env

# 3. Start Postgres (creates the tables and sample orders/tickets)
docker compose up -d

# 4. Load the help docs into Chroma  <- don't skip this
uv run python -m scripts.ingest

# 5. Start the API
uv run uvicorn app.main:app --reload       # http://localhost:8000/docs

# 6. In a second terminal, start the test UI
uv run streamlit run frontend/app.py       # http://localhost:8501
```

Try these in the UI:

- "How long do refunds take?" (answered from `returns.md`)
- "Where is my order?", then "1042" (it remembers the earlier message)
- "What's the status of ticket T-2001?"
- "Do you deliver by drone to Antarctica?" (not in the docs, so it's handed to a human. Switch to **Agent inbox** in the sidebar to reply.)

## Configuration

All settings live in `app/config.py` and are read from `.env`.

| Variable | Required | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | |
| `OPENROUTER_API_KEY` | yes | |
| `DATABASE_URL` | yes | |
| `CHAT_MODEL` | no | `gpt-6-luna` |
| `EMBEDDING_MODEL` | no | `text-embedding-3-small` |
| `RERANK_MODEL` | no | `nvidia/nemotron-3.5-rerank-8b:free` |
| `RERANK_THRESHOLD` | no | `0.3` |
| `CHROMA_PATH` | no | `chroma_data` |

Pick `RERANK_THRESHOLD` from your own data: `uv run python -m app.rag "your question"` prints the scores.

## API

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /health` | | `{"status": "ok"}` |
| `POST /chat` | `{"message", "thread_id": null}` | `{"thread_id", "status", "reply", "sources"}` |
| `GET /threads/{thread_id}/messages` | | `{"thread_id", "status", "messages": [{"role", "content"}]}` |
| `GET /handoffs` | | Open handoffs: `[{"thread_id", "question", "reason", "created_at"}]` |
| `POST /handoffs/{thread_id}/reply` | `{"reply"}` | Resumes the paused conversation with the agent's reply |

`status` is `answered` or `waiting_for_human`. `POST /chat` returns **409** while a conversation waits for a human, **429** when OpenAI rate-limits, and **503** when an AI service fails.

## Project layout

```
app/
  config.py     settings from .env (pydantic-settings)
  llm.py        the chat model
  rag.py        embeddings, Chroma search, reranking
  db.py         Postgres connection pool
  tools.py      order and ticket lookups
  handoffs.py   the human handoff queue
  prompts.py    system prompts
  graph.py      the LangGraph agent
  main.py       FastAPI app and endpoints
scripts/ingest.py   loads data/help_docs into Chroma
db/init.sql         Postgres tables and sample data
frontend/app.py     Streamlit test UI
```

## Troubleshooting

- **`ValidationError ... Field required` on startup**: a required key is missing from `.env`.
- **`Collection [help_docs] does not exist`**: run `uv run python -m scripts.ingest` from the project root.
- **Everything gets handed to a human**: you haven't ingested yet, or `RERANK_THRESHOLD` is too high for your docs.
- **Answers take 15+ seconds**: the free reranker endpoint is slow. That's expected.
- **`429` from the reranker**: the free OpenRouter tier allows 50 requests a day; a one-time $10 credit raises it to 1,000.
- **Tables missing after editing `db/init.sql`**: init scripts only run on an empty volume. Run `docker compose down -v && docker compose up -d`.
- **Port 5432 in use**: change the port mapping to `"5433:5432"` and use port 5433 in `DATABASE_URL`.

Free model endpoints log usage. Only send test data, never real customer data.
