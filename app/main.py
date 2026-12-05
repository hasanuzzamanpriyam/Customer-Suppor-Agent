"""The HTTP API. Run it with:  uv run uvicorn app.main:app --reload"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from uuid import uuid4

import httpx
import openai
from chromadb.errors import NotFoundError
from fastapi import FastAPI, HTTPException, Request
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.db import pool
from app.graph import build_graph
from app.handoffs import list_open_handoffs, resolve_handoff, save_handoff

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SupportAgent")

HANDOFF_REPLY = (
    "I'm not sure about this one, so I've passed it to a teammate. They'll reply here shortly."
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    pool.open()
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # creates LangGraph's own tables; safe to run every start
    app.state.graph = build_graph(checkpointer)
    yield
    pool.close()


app = FastAPI(title="SupportAgent", lifespan=lifespan)


# ---- Request and response shapes ------------------------------------------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None  # None = start a new conversation


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "waiting_for_human"]
    reply: str
    sources: list[str] = []


class AgentReply(BaseModel):
    reply: str = Field(min_length=1, max_length=500)


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant", "agent"]
    content: str


class ThreadMessages(BaseModel):
    thread_id: str
    status: Literal["answered", "waiting_for_human"]
    messages: list[ThreadMessage]


class Handoff(BaseModel):
    thread_id: str
    question: str
    reason: str
    created_at: datetime


class HandoffReplyResponse(BaseModel):
    thread_id: str
    status: Literal["answered"]


# ---- Helpers ------------------------------------------------------------------


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def run_graph(graph: CompiledStateGraph, graph_input: dict | Command, config: dict) -> dict:
    """Run the graph and turn provider failures into clear HTTP errors."""
    try:
        return graph.invoke(graph_input, config)
    except openai.RateLimitError:  # most specific first: it's also an APIError
        logger.exception("OpenAI rate limit or quota")
        raise HTTPException(429, "Too many requests or no credit left. Try again later.")
    except (openai.APIError, httpx.HTTPError):
        logger.exception("AI service call failed")
        raise HTTPException(503, "The AI service is unavailable. Please try again.")
    except NotFoundError:  # the Chroma collection doesn't exist yet
        logger.exception("Help docs not loaded")
        raise HTTPException(503, "Help docs aren't loaded. Run: uv run python -m scripts.ingest")


def role_of(message: BaseMessage) -> Literal["user", "assistant", "agent"]:
    if message.type == "human":
        return "user"
    elif message.name == "human_agent":
        return "agent"
    else:
        return "assistant"


# ---- Endpoints ----------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    graph: CompiledStateGraph = request.app.state.graph
    thread_id = req.thread_id or str(uuid4())
    config = thread_config(thread_id)

    if graph.get_state(config).interrupts:
        raise HTTPException(409, "This conversation is waiting for a human agent.")

    result = run_graph(graph, {"messages": [HumanMessage(req.message)]}, config)

    paused = graph.get_state(config).interrupts
    if paused:
        # Recorded here, not in the handoff node: code before interrupt() re-runs on resume.
        save_handoff(thread_id, **paused[0].value)
        return ChatResponse(thread_id=thread_id, status="waiting_for_human", reply=HANDOFF_REPLY)

    sources = list(dict.fromkeys(chunk["source"] for chunk in result["sources"]))
    return ChatResponse(
        thread_id=thread_id,
        status="answered",
        reply=result["messages"][-1].text,
        sources=sources,
    )


@app.get("/threads/{thread_id}/messages")
def thread_messages(thread_id: str, request: Request) -> ThreadMessages:
    graph: CompiledStateGraph = request.app.state.graph
    state = graph.get_state(thread_config(thread_id))
    if not state.values:
        raise HTTPException(404, "Unknown conversation.")
    return ThreadMessages(
        thread_id=thread_id,
        status="waiting_for_human" if state.interrupts else "answered",
        messages=[
            ThreadMessage(role=role_of(m), content=m.text) for m in state.values["messages"]
        ],
    )


@app.get("/handoffs")
def handoffs() -> list[Handoff]:
    return [Handoff(**row) for row in list_open_handoffs()]


@app.post("/handoffs/{thread_id}/reply")
def reply_to_handoff(
    thread_id: str, body: AgentReply, request: Request
) -> HandoffReplyResponse:
    graph: CompiledStateGraph = request.app.state.graph
    config = thread_config(thread_id)
    if not graph.get_state(config).interrupts:
        raise HTTPException(404, "No conversation is waiting on this thread.")
    run_graph(graph, Command(resume=body.reply), config)
    resolve_handoff(thread_id)
    return HandoffReplyResponse(thread_id=thread_id, status="answered")

