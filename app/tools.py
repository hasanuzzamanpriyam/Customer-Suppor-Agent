"""Lookups in our own data. Facts come from the database, never from the LLM."""

from app.db import pool


def get_order(order_id: str) -> dict | None:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT order_id, status, carrier, eta FROM orders WHERE order_id = %s",
            (order_id,),
        ).fetchone()


def get_ticket(ticket_id: str) -> dict | None:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT ticket_id, subject, status FROM tickets WHERE ticket_id = %s",
            (ticket_id,),
        ).fetchone()