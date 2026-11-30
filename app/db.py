"""One Postgres connection pool, shared by the lookups, handoffs and the checkpointer."""

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings

pool = ConnectionPool(
    settings.database_url,
    open=False,  # opened in the FastAPI lifespan (or with `with pool:` in scripts)
    max_size=10,
    kwargs={
        "autocommit": True,  # each statement is saved immediately
        "prepare_threshold": 0,  # required by LangGraph's PostgresSaver
        "row_factory": dict_row,  # rows come back as dicts: row["status"]
    },
)
