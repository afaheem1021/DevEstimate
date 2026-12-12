"""Check rendered pages and database records across the life of a task."""

import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from app import app, layer_status
from devestimate import llm
from devestimate.storage import db
from tests.support import AppTestCase, judgment, structured_response


class AppFlow(AppTestCase):
    """Follow a prediction through retries, completion, personal retraining and deletion."""

    def predicted_minutes(self, url):
        """Read the rounded work time shown to the user on a result page."""
        return float(re.search(r'id="forecast-minutes">([\d.]+)</span>', self.client.get(url).text)[1])

    def test_local_validation_precedes_the_judge(self):
        with patch("app.general_forecast") as predict:
            for description, estimate in (("", "30"), ("x" * 1001, "30"), ("Fix tests", "0"), ("Fix tests", "nan")):
                with self.subTest(description=description[:10], estimate=estimate):
                    response = self.client.post("/predict", data=self.task_form(description, estimate))
                    self.assertEqual(response.status_code, 400)
            self.judge.assert_not_called()
            predict.assert_not_called()

    def test_edited_previous_submission_preserves_changes_until_confirmed(self):
        form = self.task_form("Change the header", "12")
        first = self.client.post("/predict", data=form)
        # Back can restore an old token. A formatting change still describes
        # the original estimate, while a new value needs a fresh submission.
        retry = self.client.post("/predict", data={**form, "estimate": "12.0"})
        self.assertEqual(retry.location, first.location)
        for changes in ({"description": "Change the footer"}, {"estimate": "25"}):
            edited = {**form, **changes}
            response = self.client.post("/predict", data=edited)
            self.assertEqual(response.status_code, 409)
            self.assertIn(edited["description"], response.text)
            self.assertIn(f'value="{edited["estimate"]}"', response.text)
            token = re.search(r'name="token" value="([a-f0-9]+)"', response.text)[1]
            self.assertNotEqual(token, form["token"])
        self.judge.assert_called_once()
        confirmed = self.client.post("/predict", data={**edited, "token": token})
        self.assertEqual(confirmed.status_code, 303)
        self.assertNotEqual(confirmed.location, first.location)
        self.assertEqual(self.judge.call_count, 2)

    def test_judge_rejection_preserves_input_and_does_not_save(self):
        with patch("app.general_forecast") as predict:
            for verdict, description in (
                    (judgment("not_software"), "Buy coffee"),
                    (judgment("unclear", "The target is unspecified.", "Which component needs work?"), "Fix it")):
                with self.subTest(verdict=verdict):
                    self.judge.return_value = verdict
                    form = self.task_form(description, "12.5")
                    response = self.client.post("/predict", data=form)
                    self.assertEqual(response.status_code, 422)
                    self.assertIn('id="description-error"', response.text)
                    self.assertIn('aria-invalid="true"', response.text)
                    self.assertIn(description, response.text)
                    self.assertIn('value="12.5"', response.text)
                    self.assertIn(form["token"], response.text)
            predict.assert_not_called()
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 0)

    def test_unclear_feedback_is_escaped_and_supports_a_corrected_submission(self):
        form = self.task_form("Fix preparation", "12.5")
        reason = "The description omits the <component> being changed."
        suggestion = "Name the <component> and its behavior."
        self.judge.side_effect = [judgment("unclear", reason, suggestion), judgment("software")]
        with patch("app.general_forecast") as predict:
            rejected = self.client.post("/predict", data=form)
            self.assertEqual(rejected.status_code, 422)
            self.assertIn('aria-describedby="description-error"', rejected.text)
            feedback = re.search(r'id="description-error"[^>]*>(.*?)</div>', rejected.text, re.S)[1]
            self.assertIn(reason.replace("<component>", "&lt;component&gt;"), feedback)
            self.assertIn(suggestion.replace("<component>", "&lt;component&gt;"), feedback)
            self.assertNotIn("<component>", rejected.text)
            self.assertIn(form["description"], rejected.text)
            self.assertIn('value="12.5"', rejected.text)
            self.judge.assert_called_once_with(form["description"])
            predict.assert_not_called()
        form["description"] = "Fix data preparation in the CSV importer"
        accepted = self.client.post("/predict", data=form)
        self.assertEqual(accepted.status_code, 303)
        self.assertEqual(self.judge.call_count, 2)
        with app.app_context():
            rows = db().execute("SELECT description,estimate FROM tasks").fetchall()
            self.assertEqual([tuple(row) for row in rows], [(form["description"], 12.5)])

    def test_malformed_clarification_is_an_unavailable_service(self):
        form = self.task_form("Fix preparation", "12.5")
        malformed = structured_response(judgment("unclear", "Which component?", None))
        # Use the real response parser here. A broken reply should let the user
        # retry the check without blaming their description.
        with patch("app.judge_software_task", llm.judge_software_task), \
                patch("devestimate.llm.request_prediction", return_value=malformed) as api, \
                patch("app.general_forecast") as predict:
            response = self.client.post("/predict", data=form)
        self.assertEqual(response.status_code, 503)
        self.assertIn('role="alert"', response.text)
        self.assertNotIn('id="description-error"', response.text)
        self.assertIn(form["description"], response.text)
        self.assertIn('value="12.5"', response.text)
        api.assert_called_once()
        predict.assert_not_called()
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 0)

    def test_unavailable_judge_can_retry_without_saving_twice(self):
        form = self.task_form("Fix settings persistence", "25")
        self.judge.side_effect = [ValueError("OpenAI could not be reached."), judgment("software")]
        with patch("app.general_forecast") as predict:
            unavailable = self.client.post("/predict", data=form)
            self.assertEqual(unavailable.status_code, 503)
            self.assertIn('role="alert"', unavailable.text)
            self.assertNotIn('id="description-error"', unavailable.text)
            self.assertIn(form["description"], unavailable.text)
            self.assertIn('value="25"', unavailable.text)
            predict.assert_not_called()
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 0)
        accepted = self.client.post("/predict", data=form)
        self.assertEqual(accepted.status_code, 303)
        self.assertEqual(self.client.post("/predict", data=form).location, accepted.location)
        self.assertEqual(self.judge.call_count, 2)
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)

    def test_duplicate_while_checking_uses_one_judgment(self):
        # Events guarantee that both requests overlap, regardless of thread scheduling.
        checking, release = Event(), Event()
        form = self.task_form("Add a settings test", "30")

        def delayed_judgment(description):
            """Hold the first task check until the duplicate submission gets a response."""
            checking.set()
            if not release.wait(5):
                raise AssertionError("Timed out waiting for duplicate request")
            return judgment("software")

        self.judge.side_effect = delayed_judgment
        with ThreadPoolExecutor(1) as worker:
            first = worker.submit(app.test_client().post, "/predict", data=form)
            try:
                self.assertTrue(checking.wait(5))
                duplicate = self.client.post("/predict", data=form)
                self.assertEqual(duplicate.status_code, 409)
                self.assertIn(form["description"], duplicate.text)
            finally:
                release.set()
            accepted = first.result(timeout=15)
        self.assertEqual(accepted.status_code, 303)
        self.assertEqual(self.client.post("/predict", data=form).location, accepted.location)
        self.judge.assert_called_once_with(form["description"])

    def test_description_changes_the_forecast_and_lock(self):
        token = re.search(r'name="token" value="([a-f0-9]+)"', self.client.get("/").text)[1]
        blank = self.client.post("/predict", data=dict(description="No estimate", estimate="", token=token))
        self.assertEqual(blank.status_code, 400)
        # Hold the estimate fixed to isolate the effect of changing the description.
        first = self.submit("Fix a typo in the HTML header", "60")
        second = self.submit("Build a new reporting module from scratch", "60")
        self.assertNotEqual(self.predicted_minutes(first), self.predicted_minutes(second))
        first_page = self.client.get(first).text
        details = re.search(r'<details class="forecast-details">(.*?)</details>', first_page, re.S)[1]
        self.assertIn("No personal history when predicted.", details)
        self.assertNotIn("Median absolute error on held-out tasks", first_page)
        self.assertNotIn("chance of finishing within your estimate", first_page)
        before = self.client.get(second).text
        # A repeated finish request must preserve both the first actual time
        # and the prediction already displayed for the second task.
        self.client.post(first + "/finish", data={"actual": "10"})
        self.client.post(first + "/finish", data={"actual": "80"})
        self.assertIn("50 min under estimate", self.client.get(first).text)
        self.assertEqual(self.client.get(second).text, before)
        self.assertIn("Fix a typo in the HTML header", app.test_client().get("/history").text)
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 2)

    def test_retrain_moves_a_similar_task_toward_what_happened(self):
        done = self.submit("Fix a typo in the HTML header", "10")
        self.client.post(done + "/finish", data={"actual": "90"})   # took far longer than predicted
        self.assertIn("Retrain on my tasks", self.client.get(done).text)
        # Before retraining, a similar task is not affected by the finished one.
        before = self.submit("Fix a typo in the HTML footer", "10")
        self.assertIn("No personal history when predicted.", self.client.get(before).text)
        retrained = self.client.post("/retrain", data={"task_id": done.rsplit("/", 1)[1]})
        self.assertEqual(retrained.status_code, 303)
        page = self.client.get(retrained.location).text
        self.assertIn("Now using 1 of your finished tasks.", page)
        self.assertIn("Included in your personal layer", page)
        # After retraining, the same description is predicted to take longer, and the page says why.
        after = self.submit("Fix a typo in the HTML footer", "10")
        page = self.client.get(after).text
        self.assertGreater(self.predicted_minutes(after), self.predicted_minutes(before))
        self.assertRegex(page, r"Added [\d.]+ min · Adjustment accuracy untested")
        self.assertNotIn("Without your history", page)
        self.assertNotIn("With your history", page)
        self.assertEqual(page.count('id="forecast-minutes"'), 1)
        self.assertIn("Fix a typo in the HTML header", page)
        self.assertNotIn("Work time accuracy", page)
        self.assertNotIn('class="time-comparison"', page)
        # A task about something else is left alone, and the earlier forecast stays locked.
        other = self.submit("Write unit tests for the payment module", "10")
        self.assertIn("No similar tasks when predicted.", self.client.get(other).text)
        self.assertIn("No personal history when predicted.", self.client.get(before).text)

    def test_chance_source_is_saved_with_the_task(self):
        # Simulate a model that failed the Brier score rule during training.
        # The app falls back to estimate-only risk and marks duration as experimental.
        with patch.dict("app.BUNDLE", passes=False):
            fallback = self.submit("Fix login form", "30")
            page = self.client.get(fallback).text
            self.assertIn("Experimental", page)
            self.assertIn("Estimate-only model", page)
        # Loading a model that passes must not relabel the earlier forecast.
        self.assertIn("Estimate-only model", self.client.get(fallback).text)
        normal_url = self.submit("Fix login form", "30")
        normal = self.client.get(normal_url).text
        self.assertIn("General model · Description and estimate", normal)
        self.assertNotIn("Experimental", normal)
        # An older prediction may have a duration but no record of which risk model ran.
        with app.app_context(), db() as conn:
            conn.execute("UPDATE tasks SET chance_source=NULL WHERE id=?", (normal_url.rsplit("/", 1)[1],))
        unknown = self.client.get(normal_url).text
        self.assertIn("Saved result · Source unavailable", unknown)
        self.assertNotIn("General model · Description and estimate", unknown)
        self.assertNotIn("Estimate-only model", unknown)

    def test_other_model_versions_stay_out_of_the_personal_layer(self):
        done = self.submit("Fix a typo in the HTML header", "10")
        self.client.post(done + "/finish", data={"actual": "90"})
        self.client.post("/retrain")
        # After the general model is replaced, misses measured against the old one are not used,
        # whether or not the user has retrained since.
        with patch.dict("app.BUNDLE", version="a-later-model"):
            similar = self.submit("Fix a typo in the HTML footer", "10")
            self.assertIn("No personal history when predicted.", self.client.get(similar).text)
            retrained = self.client.post("/retrain")
            self.assertIn("Now using 0 of your finished tasks.", self.client.get(retrained.location).text)
            self.assertIn("Earlier model · Ineligible for personal retraining",
                          self.client.get(done).text)

    def test_old_task_log_is_upgraded_once(self):
        # Recreate the earlier schema before any request can add the new columns.
        old = sqlite3.connect(app.config["DATABASE"])
        old.execute("""CREATE TABLE tasks (id TEXT PRIMARY KEY, description TEXT NOT NULL, started TEXT NOT NULL,
            estimate REAL, prediction REAL NOT NULL, known_count INTEGER NOT NULL, actual REAL, finished TEXT,
            llm_value REAL, llm_model TEXT, response_id TEXT)""")
        old.execute("INSERT INTO tasks (id, description, started, estimate, prediction, known_count) "
                    "VALUES ('old', 'Old task', '2026-12-01', 10, 0.505, 0)")
        old.commit()
        old.close()
        # Several first requests arriving together must all succeed.
        with ThreadPoolExecutor(8) as pool:
            statuses = list(pool.map(lambda _: app.test_client().get("/history").status_code, range(8)))
        self.assertEqual(statuses, [200] * 8)
        page = self.client.get("/tasks/old").text
        self.assertIn("Earlier model · Estimate and prior history", page)
        self.assertIn("50.5%", page)
        self.assertNotIn('id="forecast-minutes"', page)
        self.assertIn("Fix login", self.client.get(self.submit("Fix login", "10")).text)

    def test_practice_result_stays_visible_and_out_of_history(self):
        row = self.submit("Demo task", "45")
        self.client.post(row + "/finish", data={"actual": "60", "practice": "yes"})
        self.assertIn("Excluded from personal history", self.client.get(row).text)
        actual_cell = self.client.get("/history").text.split('data-field="actual"', 1)[1].split("</td>", 1)[0]
        self.assertIn("60 min", actual_cell)
        # Retraining skips practice tasks, so a later identical task is not affected.
        retrained = self.client.post("/retrain")
        self.assertIn("Now using 0 of your finished tasks.", self.client.get(retrained.location).text)
        next_row = self.submit("Demo task", "45")
        self.assertIn("No personal history when predicted.", self.client.get(next_row).text)

    def test_history_filters_use_all_task_counts_and_saved_outcomes(self):
        with app.app_context(), db() as conn:
            conn.executemany("""INSERT INTO tasks
                (id, description, started, estimate, prediction, known_count, actual)
                VALUES (?, ?, '2026-12-01', 10, .255, 0, ?)""",
                [("first", "Finished edit", 10.25), ("second", "Pending review", None)])
        completed = self.client.get("/history?status=completed").text
        pending = self.client.get("/history?status=in-progress").text
        self.assertIn("Finished edit", completed)
        self.assertNotIn("Pending review", completed)
        self.assertIn("Pending review", pending)
        self.assertNotIn("Finished edit", pending)
        for page in (completed, pending):
            self.assertIn("25.5%", page)
            self.assertRegex(page, r"All\s*<span>\(2\)</span>")
        self.assertIn("0.25 min over", completed)
        self.assertIn("Finished edit", self.client.get("/history?status=unknown").text)
        with app.app_context(), db() as conn:
            conn.execute("UPDATE tasks SET actual=10 WHERE id='second'")
        empty = self.client.get("/history?status=in-progress").text
        self.assertIn("No tasks in progress", empty)
        self.assertIn("View all tasks", empty)

    def test_delete_requires_explicit_confirmation_and_preserves_filter(self):
        task_url = self.submit("Practice settings edit", "15")
        self.client.post(task_url + "/finish", data={"actual": "12", "practice": "yes"})
        task_id = task_url.rsplit("/", 1)[1]
        delete_url = task_url + "/delete"
        # Comparing full database dumps catches changes to related records
        # if previewing or canceling a deletion writes to any table.
        with app.app_context():
            before = list(db().iterdump())
        history = self.client.get("/history?status=completed")
        self.assertIn(delete_url, history.text)
        self.assertIn(delete_url, self.client.get(task_url).text)
        page = self.client.get(delete_url, query_string={"status": "completed", "origin": "history"})
        self.assertEqual(page.status_code, 200)
        self.assertIn("Practice settings edit", page.text)
        self.assertIn("Confirm", page.text)
        self.assertIn("Cancel", page.text)
        self.assertIn('href="/history?status=completed"', page.text)
        self.client.get("/history?status=completed")  # Cancel
        for form in ({}, {"confirm": "cancel"}):
            self.assertEqual(self.client.post(delete_url, data=form).status_code, 400)
        with app.app_context():
            self.assertEqual(list(db().iterdump()), before)

        deleted = self.client.post(delete_url, data={"confirm": "delete", "status": "completed"})
        self.assertEqual(deleted.status_code, 303)
        redirect = urlsplit(deleted.location)
        self.assertEqual(redirect.path, "/history")
        self.assertEqual(parse_qs(redirect.query)["status"], ["completed"])
        self.assertNotIn("Practice settings edit", self.client.get(deleted.location).text)
        self.assertEqual(self.client.get(task_url).status_code, 404)
        with app.app_context():
            self.assertIsNone(db().execute("SELECT 1 FROM practice_tasks WHERE task_id=?", (task_id,)).fetchone())
        self.assertIn(self.client.post(delete_url, data={"confirm": "delete"}).status_code, (303, 404))

    def test_delete_purges_linked_data_and_preserves_other_forecasts(self):
        # The later task stores two matches. Deleting one source must remove
        # its copied details while preserving the other match and the saved numbers.
        description = "Fix a typo in the HTML header"
        source = self.submit(description, "10")
        source_id = source.rsplit("/", 1)[1]
        self.client.post(source + "/finish", data={"actual": "90"})
        kept_description = "Fix a typo in the HTML sidebar"
        kept = self.submit(kept_description, "10")
        kept_id = kept.rsplit("/", 1)[1]
        self.client.post(kept + "/finish", data={"actual": "80"})
        self.client.post("/retrain")
        dependent = self.submit("Fix a typo in the HTML footer", "10")
        dependent_id = dependent.rsplit("/", 1)[1]
        saved_values = "SELECT prediction, general_minutes, personal_minutes FROM tasks WHERE id=?"
        with app.app_context(), db() as conn:
            self.assertEqual(layer_status()[0], 2)
            locked_forecast = tuple(conn.execute(saved_values, (dependent_id,)).fetchone())
            self.assertNotEqual(locked_forecast[1], locked_forecast[2])
            conn.executemany("INSERT INTO openai_duration_estimates (task_id,predicted_minutes,model,response_id) VALUES (?,?,?,?)", [
                (source_id, 12, "model", "source-time"), (dependent_id, 15, "model", "retained-time")])
            for table in ("model_reviews", "independent_forecasts"):
                conn.executemany(f"INSERT INTO {table} (task_id,value,explanation,model,response_id) VALUES (?,?,?,?,?)", [
                    (source_id, .4, "Source explanation", "model", "source-response"),
                    (dependent_id, .6, "Separate explanation", "model", "separate-response")])
        self.assertIn(description, self.client.get(dependent).text)
        self.assertEqual(self.client.post(source + "/delete", data={"confirm": "delete"}).status_code, 303)
        with app.app_context(), db() as conn:
            for table, key in (("tasks", "id"), ("practice_tasks", "task_id"), ("personal_tasks", "task_id"),
                               ("model_reviews", "task_id"), ("independent_forecasts", "task_id"),
                               ("openai_duration_estimates", "task_id")):
                self.assertIsNone(conn.execute(f"SELECT 1 FROM {table} WHERE {key}=?", (source_id,)).fetchone(), table)
            self.assertEqual(layer_status(), (1, 0))
            self.assertEqual(tuple(conn.execute(saved_values, (dependent_id,)).fetchone()), locked_forecast)
            snapshots = conn.execute("SELECT similar_used FROM tasks WHERE id=?", (dependent_id,)).fetchone()[0]
            self.assertNotIn(source_id, snapshots or "")
            self.assertNotIn(description, snapshots or "")
            matches = json.loads(snapshots)
            self.assertTrue(any(isinstance(m, dict) and m.get("id") == kept_id for m in matches))
            for match in matches:
                if isinstance(match, dict) and match.get("id") != kept_id:
                    self.assertTrue(all(match.get(key) is None for key in ("actual", "predicted", "similarity")))
            self.assertEqual(conn.execute("SELECT response_id FROM openai_duration_estimates WHERE task_id=?",
                                          (dependent_id,)).fetchone()[0], "retained-time")
            for table in ("model_reviews", "independent_forecasts"):
                self.assertEqual(conn.execute(f"SELECT response_id FROM {table} WHERE task_id=?",
                                              (dependent_id,)).fetchone()[0], "separate-response")
        page = self.client.get(dependent)
        self.assertEqual(page.status_code, 200)
        self.assertIn(kept_description, page.text)
        self.assertNotIn(source_id, page.text)
        self.assertNotIn(description, page.text)
        next_task = self.submit("Fix a typo in the HTML footer", "10")
        next_page = self.client.get(next_task).text
        self.assertIn(kept_description, next_page)
        self.assertNotIn(description, next_page)
