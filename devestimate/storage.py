"""Manage the local SQLite task log and read saved forecasts.

Each task keeps its original prediction when the user records an outcome
or retrains the personal model. Related tables use the task ID to track
practice tasks, personal training examples and optional OpenAI comparisons.

Flask routes group related writes in transactions on the shared connection
for the current request. These helpers leave commit and rollback to the caller.
"""

import sqlite3
from pathlib import Path
from threading import Lock

from flask import abort, current_app, g

# Older tasks can lack duration predictions. Nullable additions preserve those
# rows without inventing estimates or attributing them to the current model.
NEW_COLUMNS = {
    "embedding": "BLOB",       # Raw float32 bytes for comparing descriptions.
    "general_minutes": "REAL",
    "personal_minutes": "REAL",
    "similar_used": "TEXT",    # JSON list of matches, with null for deleted tasks.
    "model_version": "TEXT",
    "chance_source": "TEXT",
}
schema_lock = Lock()
schema_ready = set()  # Paths already checked by this server process.


def add_missing_columns(conn, table, columns):
    """Add absent columns from a mapping of names to SQLite types.

    SQL identifiers and types come only from the application's schema.
    SQLite placeholders can bind values but cannot substitute identifiers.
    """
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    for column, kind in columns.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")


def prepare_tables(conn):
    """Initialize a new task log or upgrade an existing one in place.

    The tasks table starts with the original layout. Applying the same
    additions to both new and existing logs preserves prior predictions
    and makes repeated initialization safe.
    """
    conn.execute("""CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY, description TEXT NOT NULL, started TEXT NOT NULL,
        estimate REAL, prediction REAL NOT NULL, known_count INTEGER NOT NULL,
        actual REAL, finished TEXT,
        llm_value REAL, llm_model TEXT, response_id TEXT)""")
    add_missing_columns(conn, "tasks", NEW_COLUMNS)

    # Practice tasks appear in history but never contribute to personalization
    # or OpenAI comparisons for later tasks.
    conn.execute("CREATE TABLE IF NOT EXISTS practice_tasks (task_id TEXT PRIMARY KEY)")

    # Each miss is the clipped log ratio of actual to general predicted
    # minutes. A positive value means the task took longer than predicted.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS personal_tasks (task_id TEXT PRIMARY KEY, miss REAL NOT NULL)"
    )

    # Earlier reviews had access to the local prediction. Independent OpenAI
    # results have their own table so the task page can label both correctly.
    conn.execute("""CREATE TABLE IF NOT EXISTS model_reviews (
        task_id TEXT PRIMARY KEY, value REAL NOT NULL, explanation TEXT NOT NULL,
        model TEXT NOT NULL, response_id TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS independent_forecasts (
        task_id TEXT PRIMARY KEY, value REAL NOT NULL, explanation TEXT NOT NULL,
        model TEXT NOT NULL, response_id TEXT NOT NULL)""")

    # Some earlier comparisons stored duration and risk together.
    add_missing_columns(conn, "independent_forecasts", {
        "predicted_minutes": "REAL",
        "minutes_model": "TEXT",
        "minutes_response_id": "TEXT",
    })

    # Commit the duration separately so a timeout during the risk request
    # lets the user retry just that step.
    conn.execute("""CREATE TABLE IF NOT EXISTS openai_duration_estimates (
        task_id TEXT PRIMARY KEY, predicted_minutes REAL NOT NULL, model TEXT NOT NULL,
        response_id TEXT NOT NULL)""")


def db():
    """Return the SQLite connection for this Flask application context.

    During a request, helpers share a connection and see each other's
    uncommitted writes. sqlite3.Row supports lookups by column name.
    Flask calls close_db when the context ends.
    """
    if "db" not in g:
        path = Path(current_app.config["DATABASE"])
        path.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(path)
        g.db.row_factory = sqlite3.Row
        # Concurrent first requests must see a fully initialized schema.
        # Cache the path only after all upgrades succeed.
        with schema_lock:
            if path not in schema_ready:
                prepare_tables(g.db)
                schema_ready.add(path)
    return g.db


def close_db(_error):
    """Close the context's connection, if opened, even when a request fails."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def prior_tasks(started):
    """Return up to 20 eligible tasks for an OpenAI comparison, oldest first.

    Use the task's UTC start timestamp as the cutoff even when the comparison
    happens later. Each row contains a description, estimate and actual time.
    Exclude practice tasks. Completed tasks qualify even before retraining.
    """
    recent = db().execute("""SELECT description, estimate, actual FROM tasks
        WHERE finished < ? AND actual IS NOT NULL AND estimate IS NOT NULL
          AND id NOT IN (SELECT task_id FROM practice_tasks)
        ORDER BY finished DESC, started DESC, id DESC LIMIT 20""", (started,)).fetchall()
    return recent[::-1]  # Reverse only after selecting the most recent 20.


def lookup(task_id):
    """Return a task and its optional comparisons as one row, or abort with 404.

    LEFT JOIN keeps local predictions visible without an OpenAI result.
    COALESCE prefers the separate duration computed without the user's
    estimate and falls back to older records. Matching response IDs show
    whether the risk calculation used that saved duration.
    """
    row = db().execute("""SELECT tasks.*, id IN (SELECT task_id FROM practice_tasks) AS practice,
                          id IN (SELECT task_id FROM personal_tasks) AS in_personal,
                          r.value AS review_value, r.explanation AS review_explanation, r.model AS review_model,
                          f.value AS forecast_value, f.explanation AS forecast_explanation, f.model AS forecast_model,
                          f.response_id AS forecast_response_id,
                          COALESCE(d.predicted_minutes, f.predicted_minutes) AS forecast_minutes,
                          COALESCE(d.model, f.minutes_model) AS minutes_model,
                          COALESCE(d.response_id, f.minutes_response_id) AS minutes_response_id,
                          d.task_id IS NOT NULL AS minutes_blind,
                          d.response_id = f.minutes_response_id AS risk_used_locked_minutes
                          FROM tasks LEFT JOIN model_reviews r ON r.task_id=tasks.id
                          LEFT JOIN independent_forecasts f ON f.task_id=tasks.id
                          LEFT JOIN openai_duration_estimates d ON d.task_id=tasks.id WHERE tasks.id=?""",
                       (task_id,)).fetchone()
    if row is None:
        abort(404)
    return row
