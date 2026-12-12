"""Flask entry point for the single-user DevEstimate app.

Run `python app.py --open` to start the local server. Follow a new task from
predict() to save_prediction() to see where the software check ends and the
local models take over. Later requests read the stored forecast by task ID.

Times are active minutes. Probabilities are fractions in [0, 1] until the
templates format them for display. A task overruns only if actual > estimate.
"""

import json
import math
import os
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

import joblib
import numpy as np
from flask import Flask, abort, redirect, render_template, request, url_for

from devestimate import DATA_DIR, MODEL_PATH
from devestimate.embeddings import embed
from devestimate.llm import (
    judge_software_task,
    load_local_key,
    predict_minutes_with_openai,
    predict_risk_with_openai,
)
from devestimate.model import forecast
from devestimate.personal import adjust, miss
from devestimate.storage import close_db, db, lookup, prior_tasks

app = Flask(__name__)
app.config.update(
    DATABASE=DATA_DIR / "tasks.sqlite3",
    MAX_CONTENT_LENGTH=16384,
    TRUSTED_HOSTS=["localhost", "127.0.0.1"],
)
app.teardown_appcontext(close_db)

# Every request in this process uses the same fitted models and version.
BUNDLE = joblib.load(MODEL_PATH)

# The threaded server can receive two clicks before the first API call returns.
# Comparisons run one at a time. New tasks only block repeats of the same token.
forecast_lock = Lock()
submission_lock = Lock()
pending_submissions = set()


def now():
    """Return a UTC timestamp that sorts chronologically in SQLite text columns."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


# Display precision varies by field. Calculations use the stored values.
@app.template_filter("minutes")
def show_minutes(value):
    """Round forecasts to tenths without displaying a small positive time as zero."""
    if 0 < value < 0.1:
        return "<0.1"
    return f"{value:.1f}".rstrip("0").rstrip(".")


@app.template_filter("recorded_minutes")
def show_recorded_minutes(value):
    """Display a user's entered minutes in decimal form without rounding to tenths."""
    return np.format_float_positional(float(value), trim="-")


@app.template_filter("delta_minutes")
def show_delta_minutes(value):
    """Show the magnitude of a time difference. The template supplies its direction."""
    magnitude = abs(value)
    if 0 < magnitude < 0.01:
        return "<0.01"
    return f"{magnitude:.2f}".rstrip("0").rstrip(".")


def general_forecast(description, estimate):
    """Predict one task locally from its description and positive estimate in minutes.

    Return the 384-element text vector, predicted minutes, overrun probability
    and risk source ('description' or 'estimate'). This function can run without
    a Flask request, a task database or an OpenAI key.
    """
    vector = embed([description])[0]
    minutes, chance = forecast(
        BUNDLE["minutes_model"], BUNDLE["overrun_step"], vector.reshape(1, -1), [estimate]
    )
    source = "description"
    # Training records whether text improved the Brier score against both
    # controls on both splits. A failed check changes only the risk source.
    if not BUNDLE["passes"]:
        chance, source = BUNDLE["baseline"].predict_proba(np.log([[estimate]]))[:, 1], "estimate"
    return vector, float(minutes[0]), float(chance[0]), source


def personal_forecast(general_minutes, vector):
    """Adjust a duration using errors on similar tasks from the current model version.

    Return adjusted minutes, a snapshot of the matching tasks and the total
    number of eligible examples. Eligible tasks can fall below the similarity
    threshold, so the last count can exceed the number of matches.
    """
    rows = db().execute("""SELECT t.id, t.description, t.actual, t.general_minutes, t.embedding, p.miss
                           FROM personal_tasks p JOIN tasks t ON t.id=p.task_id
                           WHERE t.model_version=? ORDER BY t.finished, t.id""", (BUNDLE["version"],)).fetchall()
    # Reconstruct each cached float32 vector in the order used by adjust().
    past = [(np.frombuffer(r["embedding"], dtype=np.float32), r["miss"]) for r in rows]
    minutes, matches = adjust(general_minutes, vector, past)
    # Each match indexes the same position in both 'past' and 'rows'.
    similar = [
        {
            "id": rows[i]["id"],
            "description": rows[i]["description"],
            "predicted": rows[i]["general_minutes"],
            "actual": rows[i]["actual"],
            "similarity": round(similarity, 2),
        }
        for i, similarity in matches
    ]
    return minutes, similar, len(rows)


def layer_status():
    """Return counts of current-version tasks already included and waiting for retraining."""
    using = db().execute("""SELECT COUNT(*) FROM personal_tasks p JOIN tasks t ON t.id=p.task_id
        WHERE t.model_version=?""", (BUNDLE["version"],)).fetchone()[0]
    waiting = db().execute("""SELECT COUNT(*) FROM tasks WHERE actual IS NOT NULL AND model_version=?
        AND id NOT IN (SELECT task_id FROM practice_tasks)
        AND id NOT IN (SELECT task_id FROM personal_tasks)""", (BUNDLE["version"],)).fetchone()[0]
    return using, waiting


def retrain_notice():
    """Use the redirect flag to show a notice, reading the actual count from SQLite."""
    count = request.args.get("retrained", "")
    if count.isdigit():
        included, _ = layer_status()
        return f"Retrained on your tasks. Now using {included} of your finished tasks."


def positive(value):
    """Accept positive, finite minutes up to ten million or raise ValueError with user feedback."""
    try:
        number = float(value)
        if math.isfinite(number) and 0 < number <= 10_000_000:
            return number
    except (ValueError, TypeError):
        pass
    raise ValueError("Enter a positive number of minutes, up to 10 million.")


@app.before_request
def local_forms_only():
    """Reject POSTs with a different Origin. Requests without that header are allowed."""
    if request.method == "POST" and request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
        abort(403)


@app.get("/")
def home():
    """Give each new form a unique token that becomes the task ID on success."""
    return render_template("home.html", token=uuid4().hex)


@app.post("/predict")
def predict():
    """Validate a submission, check its scope and redirect to the saved forecast.

    The form keeps its input on validation errors (400), conflicting submissions
    (409), rejected or unclear tasks (422) and failed OpenAI checks (503).
    """
    description = request.form.get("description", "").strip()
    raw = request.form.get("estimate", "").strip()
    task_id = request.form.get("token", "")
    if len(task_id) != 32 or not all(c in "0123456789abcdef" for c in task_id):
        abort(400)

    def form_error(message, status, field=None, suggestion=None, *, token=task_id):
        """Redisplay the submitted values and attach feedback to the relevant field."""
        return render_template(
            "home.html",
            token=token,
            description=description,
            estimate=raw,
            error=message,
            invalid_field=field,
            suggestion=suggestion,
        ), status

    # Reserve the token under the lock, then release the lock before the network
    # call so a different task can be checked while the first request waits.
    with submission_lock:
        saved = db().execute("SELECT description, estimate FROM tasks WHERE id=?", (task_id,)).fetchone()
        if saved is not None:
            # Back can restore a submitted form. Preserve edits without silently
            # reopening a different prediction or charging for another check.
            try:
                same_estimate = positive(raw) == saved["estimate"]
            except ValueError:
                same_estimate = False
            if description == saved["description"] and same_estimate:
                return redirect(url_for("detail", task_id=task_id), 303)
            return form_error(
                "The original prediction is saved. Submit again to predict your edited task.",
                409,
                token=uuid4().hex,
            )
        if task_id in pending_submissions:
            return form_error("This submission is already being checked.", 409)
        pending_submissions.add(task_id)
    try:
        # Catch blank descriptions and invalid estimates locally before calling OpenAI.
        if not 1 <= len(description) <= 1000:
            return form_error("Describe the task in 1 to 1,000 characters.", 400, "description")
        try:
            estimate = positive(raw)
        except ValueError as exc:
            return form_error(str(exc), 400, "estimate")

        # The task check receives only the description. A rejection leaves no saved task.
        try:
            verdict = judge_software_task(description)
        except ValueError as exc:
            return form_error(f"Couldn’t check the task. {exc}", 503)
        if verdict["classification"] == "not_software":
            return form_error(
                "This falls outside software work. Enter a software task to continue.", 422, "description"
            )
        if verdict["classification"] == "unclear":
            return form_error(verdict["reason"], 422, "description", suggestion=verdict["suggestion"])
        if verdict["classification"] != "software":
            return form_error("Couldn’t verify the task. Please try again.", 503)
        return save_prediction(task_id, description, estimate)
    finally:
        # Release the token on every exit, including an API failure or a request to revise the text.
        with submission_lock:
            pending_submissions.discard(task_id)


def save_prediction(task_id, description, estimate):
    """Store the original risk, both durations and the evidence behind the adjustment."""
    vector, general_minutes, chance, source = general_forecast(description, estimate)
    with db() as conn:
        # Hold one write transaction from reading the personal history through
        # saving the result, so a deletion cannot leave stale match details.
        conn.execute("BEGIN IMMEDIATE")
        personal_minutes, similar, layer_size = personal_forecast(general_minutes, vector)
        conn.execute(
            """INSERT OR IGNORE INTO tasks
            (id, description, started, estimate, prediction, known_count,
             embedding, general_minutes, personal_minutes, similar_used, model_version, chance_source)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                task_id, description, now(), estimate, chance, layer_size,
                vector.tobytes(), general_minutes, personal_minutes, json.dumps(similar),
                BUNDLE["version"], source,
            ),
        )
    return redirect(url_for("detail", task_id=task_id), 303)


def result_page(row, error=None):
    """Render a saved task and preview how many earlier tasks a comparison would share."""
    # Read the evidence saved with the prediction. A null match marks a past
    # task that has since been deleted. Its original contribution is already in the saved time.
    matches = json.loads(row["similar_used"] or "[]")
    api_enabled = bool(os.getenv("OPENAI_API_KEY"))
    needs_time = row["forecast_minutes"] is None
    needs_risk = row["forecast_value"] is None and row["estimate"] is not None
    shared_tasks = len(prior_tasks(row["started"])) if api_enabled and (needs_time or needs_risk) else 0
    return render_template(
        "result.html",
        t=row,
        error=error,
        notice=retrain_notice(),
        compare_error=bool(error and request.endpoint == "compare"),
        similar=[match for match in matches if match is not None],
        removed_matches=matches.count(None),
        current_model=row["model_version"] == BUNDLE["version"],
        api_enabled=api_enabled,
        shared_tasks=shared_tasks,
    )


@app.get("/tasks/<task_id>")
def detail(task_id):
    """Reopen the stored result without recomputing it or requesting another comparison."""
    return result_page(lookup(task_id))


@app.route("/tasks/<task_id>/delete", methods=["GET", "POST"])
def delete_task(task_id):
    """Preview deletion on GET and remove the task and its linked records on confirmed POST.

    Preserve the active history filter when returning to the list. Redact
    copied match details while retaining later tasks' original predictions.
    """
    status = request.values.get("status")
    history_args = {"status": status} if status in ("completed", "in-progress") else {}
    if request.method in ("GET", "HEAD"):
        cancel_url = (url_for("detail", task_id=task_id) if request.args.get("origin") == "detail"
                      else url_for("history", **history_args))
        return render_template("delete_task.html", t=lookup(task_id), status=status or "all",
                               cancel_url=cancel_url)

    if request.form.get("confirm") != "delete":
        abort(400)
    with db() as conn:
        # Remove the task and its related records together. A failed cleanup
        # rolls back the transaction so a partial deletion cannot be committed.
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("BEGIN IMMEDIATE")
        for table in (
            "personal_tasks", "practice_tasks", "model_reviews",
            "independent_forecasts", "openai_duration_estimates",
        ):
            conn.execute(f"DELETE FROM {table} WHERE task_id=?", (task_id,))
        conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))

        # Other forecasts store copies of matching tasks. A null entry preserves
        # the count without retaining the deleted task's identity or data.
        rows = conn.execute("""SELECT id, similar_used FROM tasks
                               WHERE similar_used IS NOT NULL AND similar_used != '[]'""").fetchall()
        for row in rows:
            matches = json.loads(row["similar_used"])
            redacted = [None if match is not None and match["id"] == task_id else match
                        for match in matches]
            if matches != redacted:
                conn.execute("UPDATE tasks SET similar_used=? WHERE id=?", (json.dumps(redacted), row["id"]))
    return redirect(url_for("history", deleted=1, **history_args), 303)


@app.post("/tasks/<task_id>/compare")
def compare(task_id):
    """Request only missing parts of an independent OpenAI comparison.

    A new comparison estimates duration first, then uses that saved time and
    the user's estimate for risk. Older probability-only results require an
    explicit request to add a duration. A failed step can be retried.
    """
    # Hold the lock from the cache check through the write to avoid duplicate API calls.
    with forecast_lock:
        row = lookup(task_id)
        needs_time = row["forecast_minutes"] is None and (
            row["forecast_value"] is None or request.form.get("add_time") == "1")
        needs_risk = row["forecast_value"] is None and row["estimate"] is not None
        if needs_time or needs_risk:
            history = [
                {"task": r["description"], "estimate_minutes": r["estimate"], "actual_minutes": r["actual"]}
                for r in prior_tasks(row["started"])
            ]
            try:
                if needs_time:
                    # The current estimate never enters the duration request. Commit this
                    # answer first so retrying risk always uses the same saved duration.
                    minutes, model, response_id = predict_minutes_with_openai(row["description"], history)
                    with db() as conn:
                        conn.execute(
                            """INSERT OR IGNORE INTO openai_duration_estimates
                            (task_id, predicted_minutes, model, response_id)
                            SELECT id, ?, ?, ? FROM tasks WHERE id=?""",
                            (minutes, model, response_id, task_id),
                        )
                    row = lookup(task_id)
                if needs_risk:
                    risk, explanation, model, response_id = predict_risk_with_openai(
                        row["description"], row["estimate"], history, row["forecast_minutes"]
                    )
                    with db() as conn:
                        # Bind the risk to its duration. If the task was deleted while
                        # OpenAI was running, the duration row will also be gone.
                        conn.execute(
                            """INSERT OR IGNORE INTO independent_forecasts
                            (task_id, value, explanation, model, response_id, minutes_response_id)
                            SELECT task_id, ?, ?, ?, ?, response_id FROM openai_duration_estimates
                            WHERE task_id=? AND response_id=?""",
                            (risk, explanation, model, response_id, task_id, row["minutes_response_id"]),
                        )
            except ValueError as exc:
                return result_page(lookup(task_id), str(exc)), 503
    return redirect(url_for("detail", task_id=task_id, comparison=1, _anchor="openai-comparison"), 303)


@app.post("/tasks/<task_id>/finish")
def finish(task_id):
    """Record active minutes once. Practice tasks stay visible but are excluded from learning."""
    row = lookup(task_id)
    try:
        actual = positive(request.form.get("actual"))
    except ValueError as exc:
        return result_page(row, str(exc)), 400
    with db() as conn:
        # The first save fixes both the actual time and the practice choice.
        # A repeated submit cannot overwrite the time or change history eligibility.
        saved = conn.execute("UPDATE tasks SET actual=?, finished=? WHERE id=? AND actual IS NULL",
                             (actual, now(), task_id))
        if saved.rowcount and request.form.get("practice") == "yes":
            conn.execute("INSERT OR IGNORE INTO practice_tasks VALUES (?)", (task_id,))
    return redirect(url_for("detail", task_id=task_id), 303)


@app.post("/retrain")
def retrain():
    """Rebuild personal examples from completed, non-practice tasks in one transaction.

    Measure misses against the original general forecast to avoid feeding
    previous personal adjustments back into training. The fitted model file
    and saved forecasts remain unchanged.
    """
    with db() as conn:
        conn.execute("DELETE FROM personal_tasks")
        rows = conn.execute("""SELECT id, actual, general_minutes FROM tasks
            WHERE actual IS NOT NULL AND model_version=?
            AND id NOT IN (SELECT task_id FROM practice_tasks)""", (BUNDLE["version"],)).fetchall()
        conn.executemany("INSERT INTO personal_tasks VALUES (?,?)",
                         [(r["id"], miss(r["actual"], r["general_minutes"])) for r in rows])
    task_id = request.form.get("task_id", "")
    if db().execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone():
        return redirect(url_for("detail", task_id=task_id, retrained=len(rows)), 303)
    return redirect(url_for("history", retrained=len(rows)), 303)


@app.get("/history")
def history():
    """List tasks newest first with optional status filtering and retraining counts."""
    tasks = db().execute("""SELECT id, description, estimate, personal_minutes, prediction, actual
                            FROM tasks ORDER BY started DESC, id DESC""").fetchall()
    # Count the full log before applying the selected filter, so each tab's
    # count still describes the whole history.
    completed = sum(t["actual"] is not None for t in tasks)
    counts = {"all": len(tasks), "completed": completed, "in-progress": len(tasks) - completed}
    status = request.args.get("status", "all")
    if status not in counts:
        status = "all"
    if status != "all":
        tasks = [t for t in tasks if (t["actual"] is not None) == (status == "completed")]
    using, waiting = layer_status()
    return render_template(
        "history.html",
        tasks=tasks,
        counts=counts,
        status=status,
        using=using,
        waiting=waiting,
        notice="Task deleted." if request.args.get("deleted") == "1" else retrain_notice(),
    )


if __name__ == "__main__":
    import sys
    import webbrowser
    from werkzeug.serving import make_server

    # Keep credential lookup and model warm-up out of module imports and tests.
    load_local_key()
    # Upgrade the task log and load the sentence model now, before any page is served.
    with app.app_context():
        db()
    print("Loading the description model...", flush=True)
    embed(["warm up"])

    with make_server("127.0.0.1", 8501, app, threaded=True) as server:
        url = "http://127.0.0.1:8501/"
        print(f"DevEstimate is running at {url}  (Control-C to stop)", flush=True)
        if "--open" in sys.argv:
            webbrowser.open(url)
        server.serve_forever()
