"""The agent as a LangGraph graph: classify -> (FAQ | order | ticket | human) -> reply.

    classify ──faq────► retrieve ──confident──► answer
             ├─order──► lookup_order     └─low score─► handoff
             ├─ticket─► lookup_ticket
             └─human──► handoff
"""

from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_chat_model
from app.prompts import ANSWER_PROMPT, ROUTER_PROMPT
from app.rag import rerank, search
from app.tools import get_order, get_ticket

HISTORY = 10  # how many recent messages the model sees


class State(MessagesState):
    """The shared clipboard every node reads from and writes to. `messages` comes from MessagesState."""

    intent: str
    order_id: str | None
    ticket_id: str | None
    sources: list[dict]
    handoff_reason: str | None


class Route(BaseModel):
    """What the router LLM must fill in. Fields are required but may be null."""

    intent: Literal["faq", "order_status", "ticket_status", "human"]
    order_id: str | None = Field(description="Order number the customer typed, digits only, or null")
    ticket_id: str | None = Field(description="Ticket ID the customer typed, like T-2001, or null")


# ---- Nodes ------------------------------------------------------------------


def classify(state: State) -> dict:
    router = get_chat_model().with_structured_output(Route)
    route = router.invoke([SystemMessage(ROUTER_PROMPT), *state["messages"][-HISTORY:]])
    return {
        "intent": route.intent,
        "order_id": route.order_id,
        "ticket_id": route.ticket_id,
        "sources": [],  # reset per-turn state so old sources don't leak into this turn
        "handoff_reason": "Customer asked for a human" if route.intent == "human" else None,
    }


def retrieve(state: State) -> dict:
    question = state["messages"][-1].content
    chunks = rerank(question, search(question))
    if not chunks or chunks[0]["score"] < settings.rerank_threshold:
        return {"sources": [], "handoff_reason": "Low confidence: the help docs don't cover this"}
    return {"sources": chunks, "handoff_reason": None}


def answer(state: State) -> dict:
    docs = "\n\n".join(f"[{chunk['source']}]\n{chunk['content']}" for chunk in state["sources"])
    # Joined, not .format()-ed: help docs may contain { } characters.
    system = SystemMessage(ANSWER_PROMPT + "\n\nHelp docs:\n\n" + docs)
    reply = get_chat_model().invoke([system, *state["messages"][-HISTORY:]])
    return {"messages": [reply]}


def lookup_order(state: State) -> dict:
    if not state["order_id"]:
        return {"messages": [AIMessage("Sure! What's your order number?")]}
    order_id = state["order_id"].strip().lstrip("#")
    order = get_order(order_id)
    if order is None:
        text = f"I couldn't find order {order_id}. Could you double-check the number?"
    else:
        # The reply is built from the database row, so the facts can't be paraphrased wrongly.
        text = f"Order {order_id} is {order['status']}."
        if order["carrier"]:
            text += f" Carrier: {order['carrier']}."
        if order["eta"]:
            text += f" Expected delivery: {order['eta']}."
    return {"messages": [AIMessage(text)]}


def lookup_ticket(state: State) -> dict:
    if not state["ticket_id"]:
        return {"messages": [AIMessage("Sure! What's your ticket ID? It looks like T-2001.")]}
    ticket_id = state["ticket_id"].strip().upper()
    ticket = get_ticket(ticket_id)
    if ticket is None:
        text = f"I couldn't find ticket {ticket_id}. Could you double-check the ID?"
    else:
        text = f"Ticket {ticket_id} (\"{ticket['subject']}\") is {ticket['status']}."
    return {"messages": [AIMessage(text)]}


def handoff(state: State) -> dict:
    # interrupt() saves the state and pauses. When resumed with Command(resume=reply),
    # this node runs again FROM THE TOP and interrupt() returns the reply.
    # So: no side effects above this line.
    reply = interrupt(
        {"question": state["messages"][-1].content, "reason": state["handoff_reason"]}
    )
    return {"messages": [AIMessage(reply, name="human_agent")]}


# ---- Routing ----------------------------------------------------------------


def route_after_classify(state: State) -> str:
    return {
        "faq": "retrieve",
        "order_status": "lookup_order",
        "ticket_status": "lookup_ticket",
        "human": "handoff",
    }[state["intent"]]


def route_after_retrieve(state: State) -> str:
    return "handoff" if state["handoff_reason"] else "answer"


# ---- Wiring -------------------------------------------------------------------

builder = StateGraph(State)
for node in (classify, retrieve, answer, lookup_order, lookup_ticket, handoff):
    builder.add_node(node)  # the node's name is the function's name

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_after_classify)
builder.add_conditional_edges("retrieve", route_after_retrieve)
for node in ("answer", "lookup_order", "lookup_ticket", "handoff"):
    builder.add_edge(node, END)


def build_graph(checkpointer=None):
    return builder.compile(checkpointer=checkpointer)
