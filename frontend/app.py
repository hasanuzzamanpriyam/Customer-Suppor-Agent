"""SupportAgent UI.

Run from the project root, with the backend already running:
    uv run streamlit run frontend/app.py
Then open http://localhost:8501
"""

import os
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

import httpx
import streamlit as st

API_URL = os.getenv("SupportAgent_API_URL", "http://localhost:8000").rstrip("/")
POLL_SECONDS = 3

SUGGESTIONS = [
    ("📦", "Where is my order 1042?"),
    ("🎫", "What's the status of ticket T-2001?"),
    ("↩️", "What is your return policy?"),
    ("🧑‍💼", "I'd like to talk to a human"),
]

st.set_page_config(
    page_title="SupportAgent",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="expanded",
)
st.markdown(
    f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

state = st.session_state
state.setdefault("thread_id", None)  # sent back to the backend so it remembers the chat
state.setdefault("messages", [])     # [{"role", "content", "sources"}] shown in the chat
state.setdefault("waiting", False)   # True while a human agent has to reply


def html(markup: str) -> None:
    """Render raw HTML. Keep the markup on one line: indented lines turn into code blocks."""
    st.markdown(markup, unsafe_allow_html=True)


# ---- Talking to the backend ----------------------------------------------
def call_api(method: str, path: str, body: dict | None = None):
    """Call the backend. Returns (data, error_message, status_code)."""
    try:
        response = httpx.request(method, API_URL + path, json=body, timeout=60)
    except httpx.HTTPError as exc:
        return None, f"Could not reach the backend at {API_URL} ({exc})", None
    if response.is_success:
        return response.json(), None, response.status_code
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return None, f"{response.status_code}: {detail}", response.status_code


@st.cache_data(ttl=5, show_spinner=False)
def backend_is_up() -> bool:
    try:
        return httpx.get(API_URL + "/health", timeout=2).is_success
    except httpx.HTTPError:
        return False


def time_ago(iso: str) -> str:
    try:
        created = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return ""
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    seconds = int((datetime.now(timezone.utc) - created).total_seconds())
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} d ago"


# ---- Restore a conversation after a page reload -----------------------------
# The thread id lives in the URL (?thread=...), so a reload can fetch the history from the backend.
def restore_thread() -> None:
    thread = st.query_params.get("thread")
    if state.thread_id is not None or not thread:
        return
    data, error, status = call_api("GET", f"/threads/{quote(thread)}/messages")
    if error:
        if status == 404:  # unknown thread: drop the stale link
            del st.query_params["thread"]
        return
    state.thread_id = thread
    state.messages = [{"role": m["role"], "content": m["content"]} for m in data["messages"]]
    state.waiting = data["status"] == "waiting_for_human"


def sync_url() -> None:
    if state.thread_id:
        st.query_params["thread"] = state.thread_id
    elif "thread" in st.query_params:
        del st.query_params["thread"]


# ---- Customer chat --------------------------------------------------------
def show_message(msg: dict) -> None:
    role = msg["role"]
    if role == "notice":
        is_error = msg["content"].startswith("Error:")
        icon = "⚠️" if is_error else "🧑‍💼"
        html(
            f'<div class="rai-notice{" error" if is_error else ""}">'
            f"{icon} {escape(msg['content'])}</div>"
        )
        return

    avatar = {"agent": "🧑‍💼", "assistant": "✨"}.get(role)  # customers keep the default avatar
    with st.chat_message("user" if role == "user" else "assistant", avatar=avatar):
        if role == "agent":
            html('<span class="rai-agent-marker"></span><span class="rai-role">Support agent</span>')
        st.markdown(msg["content"])
        if msg.get("sources"):
            chips = "".join(
                f'<span class="rai-chip">📄 {escape(s)}</span>' for s in dict.fromkeys(msg["sources"])
            )
            html(f'<div class="rai-sources">{chips}</div>')


def send(text: str) -> None:
    state.messages.append({"role": "user", "content": text})
    with st.spinner("Thinking..."):
        data, error, _ = call_api("POST", "/chat", {"message": text, "thread_id": state.thread_id})
    if error:
        state.messages.append({"role": "notice", "content": f"Error: {error}"})
        return
    state.thread_id = data["thread_id"]
    sync_url()
    if data["status"] == "waiting_for_human":
        state.messages.append({"role": "notice", "content": data["reply"]})
        state.waiting = True
    else:
        state.messages.append(
            {"role": "assistant", "content": data["reply"], "sources": data.get("sources", [])}
        )


@st.fragment(run_every=POLL_SECONDS)
def wait_for_agent() -> None:
    """Re-runs every few seconds until a human agent has replied."""
    html(
        '<div class="rai-waiting"><span class="rai-dots"><i></i><i></i><i></i></span>'
        f"A teammate is reviewing your question. Checking every {POLL_SECONDS} seconds.</div>"
    )
    data, error, _ = call_api("GET", f"/threads/{quote(state.thread_id)}/messages")
    if error or data["status"] != "answered":
        return
    last = data["messages"][-1]
    state.messages.append({"role": last["role"], "content": last["content"]})
    state.waiting = False
    st.rerun()  # full rerun: show the reply and re-enable the chat input


def page_header(title: str, subtitle: str, pill: str = "") -> None:
    html(
        f'<div class="rai-header"><div><div class="rai-title">{title}</div>'
        f'<div class="rai-sub">{subtitle}</div></div>{pill}</div>'
    )


def welcome() -> None:
    html(
        '<div class="rai-hero"><div class="rai-hero-badge">✨</div>'
        "<h1>How can we help today?</h1>"
        "<p>Ask about returns, track an order or check a support ticket. "
        "If I can't answer, a real person steps in.</p></div>"
        '<div class="rai-suggest-label">Try asking</div>'
    )
    columns = st.columns(2)
    for i, (icon, text) in enumerate(SUGGESTIONS):
        if columns[i % 2].button(f"{icon}  {text}", key=f"suggest-{i}", use_container_width=True):
            send(text)
            st.rerun()


def customer_view() -> None:
    restore_thread()
    pill = (
        '<span class="rai-pill wait"><span class="rai-dot"></span>Waiting for agent</span>'
        if state.waiting
        else '<span class="rai-pill ok"><span class="rai-dot"></span>Online</span>'
    )
    page_header("Customer chat", "Instant answers, with a human one message away.", pill)

    if state.messages:
        left, right = st.columns([3, 1])
        thread = escape((state.thread_id or "")[:8])
        left.markdown(
            f'<div class="rai-thread">Conversation <code>{thread}</code></div>',
            unsafe_allow_html=True,
        )
        if right.button("＋ New chat", use_container_width=True):
            state.thread_id, state.messages, state.waiting = None, [], False
            sync_url()
            st.rerun()
    else:
        welcome()

    for msg in state.messages:
        show_message(msg)
    if state.waiting:
        wait_for_agent()

    prompt = st.chat_input(
        "Ask about returns, an order (e.g. 1042) or a ticket (e.g. T-2001)",
        disabled=state.waiting,
    )
    if prompt:
        show_message({"role": "user", "content": prompt})
        send(prompt)
        st.rerun()


# ---- Human agent inbox ----------------------------------------------------
def agent_view() -> None:
    page_header("Agent inbox", "Conversations the assistant handed over to you.")

    data, error, status = call_api("GET", "/handoffs")
    if status == 404:
        st.info("Inbox not available: this backend has no /handoffs endpoint.")
        return
    if error:
        st.error(error)
        return

    top = st.columns([4, 1])
    top[1].button("↻ Refresh", use_container_width=True)  # any click reruns the page

    if not data:
        html(
            '<div class="rai-empty"><div class="big">🎉</div><b>All caught up</b>'
            "<span>No conversations are waiting for a human.</span></div>"
        )
        return

    html(
        f'<div class="rai-stats"><div class="rai-stat"><b>{len(data)}</b>'
        f"<span>Waiting for a reply</span></div></div>"
    )

    for item in data:
        with st.container(border=True, key=f"card-{item['thread_id']}"):
            html(
                f'<div class="rai-meta"><span class="rai-tag">{escape(item["reason"])}</span>'
                f'<small>{escape(time_ago(item.get("created_at", "")))} · '
                f'thread {escape(item["thread_id"][:8])}</small></div>'
                f'<div class="rai-question">{escape(item["question"])}</div>'
            )
            with st.form(key=f"reply-{item['thread_id']}", clear_on_submit=True):
                reply = st.text_area(
                    "Your reply to the customer",
                    placeholder="Write your reply to the customer...",
                    label_visibility="collapsed",
                )
                if st.form_submit_button("Send reply", type="primary"):
                    if not reply.strip():
                        st.warning("Type a reply first.")
                        continue
                    _, error, _ = call_api(
                        "POST", f"/handoffs/{quote(item['thread_id'])}/reply", {"reply": reply.strip()}
                    )
                    if error:
                        st.error(error)
                    else:
                        st.toast("Reply sent to the customer.", icon="✅")
                        st.rerun()


# ---- Page layout -----------------------------------------------------------
with st.sidebar:
    html(
        '<div class="rai-brand"><div class="rai-logo">R</div><div>'
        '<div class="rai-brand-name">SupportAgent</div>'
        '<div class="rai-brand-tag">Customer support, solved</div></div></div>'
    )
    view = st.radio(
        "View",
        ["💬  Customer chat", "🧑‍💼  Agent inbox"],
        label_visibility="collapsed",
    )
    up = backend_is_up()
    html(
        f'<div class="rai-backend"><span class="rai-dot {"ok" if up else "bad"}"></span>'
        f'<div>{"Backend connected" if up else "Backend unreachable"}<br>'
        f"<code>{escape(API_URL)}</code></div></div>"
    )

if view.endswith("Customer chat"):
    customer_view()
else:
    agent_view()

