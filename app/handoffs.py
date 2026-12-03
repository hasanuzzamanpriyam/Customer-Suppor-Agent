"""The queue of conversations waiting for a human agent."""

from app.db import pool


def save_handoff(thread_id: str, question: str, reason: str) -> None:
    # ON CONFLICT: a thread that escalates a second time is simply reopened.
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO handoffs (thread_id, question, reason)
            VALUES (%s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE
            SET question = EXCLUDED.question, reason = EXCLUDED.reason,
                created_at = now(), resolved_at = NULL
            """,
            (thread_id, question, reason),
        )


def list_open_handoffs() -> list[dict]:
    with pool.connection() as conn:
        return conn.execute(
            """
            SELECT thread_id, question, reason, created_at
            FROM handoffs
            WHERE resolved_at IS NULL
            ORDER BY created_at
            """
        ).fetchall()


def resolve_handoff(thread_id: str) -> None:
    with pool.connection() as conn:
        conn.execute("UPDATE handoffs SET resolved_at = now() WHERE thread_id = %s", (thread_id,))
