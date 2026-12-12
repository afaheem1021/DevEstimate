"""Verify the OpenAI requests and saved comparisons with simulated replies."""

import io
import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from app import app
from devestimate import llm
from devestimate.storage import db, prior_tasks
from tests.support import AppTestCase, judgment, structured_response


class ComparisonTests(AppTestCase):
    """Check which inputs each request receives and what survives a retry."""

    def test_comparison_uses_only_the_last_twenty_eligible_tasks(self):
        with app.app_context(), db() as conn:
            # Tasks 1–22 qualify. Later rows exercise the exclusions, including
            # a completion exactly at the cutoff. The request should contain 3–22.
            tasks = [(str(i), 10, 12, f"2026-01-{i:02d}") for i in range(1, 23)]
            tasks.extend([("missing estimate", None, 21, "2026-01-23"), ("practice", 5, 5, "2026-01-24"),
                          ("missing actual", 4, None, "2026-01-25"), ("too late", 6, 7, "2026-01-26")])
            conn.executemany("""INSERT INTO tasks
                (id, description, started, prediction, known_count, estimate, actual, finished)
                VALUES (?, ?, '2026-01-01', 0.5, 0, ?, ?, ?)""", [(row[0], *row) for row in tasks])
            conn.execute("INSERT INTO practice_tasks VALUES ('practice')")
            history = prior_tasks("2026-01-26")
            self.assertEqual([row["description"] for row in history], [str(i) for i in range(3, 23)])

    def test_api_paths_cache_and_failure(self):
        past = self.submit("Change sign-in label", "20")
        self.client.post(past + "/finish", data={"actual": "25"})
        row = self.submit("Fix login form", "30")
        # Both older forecast types should remain available beside a new independent forecast.
        with app.app_context(), db() as conn:
            conn.execute("UPDATE tasks SET llm_value=.46, llm_model='old-model' WHERE id=?",
                         (row.rsplit("/", 1)[1],))

            conn.execute("INSERT INTO model_reviews VALUES (?,?,?,?,?)",
                         (row.rsplit("/", 1)[1], .70, "Legacy rationale", "review-model", "review-id"))
        with patch.dict("os.environ", OPENAI_API_KEY=""):
            self.assertEqual(self.client.post(row + "/compare").status_code, 503)
            self.assertIn("Chance of exceeding 30 min", self.client.get(row).text)
        with patch.dict("os.environ", OPENAI_API_KEY="test-only", OPENAI_MODEL=""):
            ready_page = self.client.get(row).text
            self.assertIn("OpenAI estimates time first, then receives your estimate for risk.", ready_page)
            self.assertIn("1 past task", ready_page)
            with patch("devestimate.llm.urlopen", side_effect=TimeoutError):
                retry = self.client.post(row + "/compare")
                self.assertEqual(retry.status_code, 503)
                self.assertIn(">Retry</button>", retry.text)
            explanation = "Earlier work took longer than estimated."
            duration = structured_response({"predicted_minutes": 37.5})
            duration.update(id="time-id", model="time-model")
            risk = structured_response({"overrun_probability": .62, "explanation": explanation})
            # Replace the HTTP stream so the real JSON encoder and parser both run.
            replies = [io.BytesIO(json.dumps(result).encode()) for result in (duration, risk)]
            with patch("devestimate.llm.urlopen", side_effect=replies) as send:
                accepted = self.client.post(row + "/compare")
                self.assertEqual(accepted.status_code, 303)
                self.assertEqual(self.client.post(row + "/compare").status_code, 303)
                page = self.client.get(accepted.location).text
                self.assertEqual(send.call_count, 2)
                time_payload, risk_payload = [json.loads(call.args[0].data) for call in send.call_args_list]
                for payload in (time_payload, risk_payload):
                    self.assertEqual(payload["model"], "gpt-6.2-astra")
                    self.assertEqual(payload["reasoning"], {"effort": "high"})
                    self.assertEqual(payload["service_tier"], "ultrafast")
                    self.assertIs(payload["store"], False)
                    self.assertTrue(payload["text"]["format"]["strict"])
                    self.assertNotIn("previous_response_id", payload)
                # The current estimate enters only the risk request. Old estimates in
                # completed history remain valid context for the independent duration.
                context = {"task": "Fix login form", "previous_tasks_oldest_first": [
                    {"task": "Change sign-in label", "estimate_minutes": 20, "actual_minutes": 25}]}
                self.assertEqual(json.loads(time_payload["input"]), context)
                self.assertEqual(json.loads(risk_payload["input"]), {
                    **context, "estimate_minutes": 30, "predicted_minutes": 37.5})
                self.assertEqual(time_payload["text"]["format"]["schema"]["required"], ["predicted_minutes"])
                self.assertEqual(set(risk_payload["text"]["format"]["schema"]["required"]),
                                 {"overrun_probability", "explanation"})
            with app.app_context():
                task_id = row.rsplit("/", 1)[1]
                risk_row = db().execute("""SELECT value, explanation, model, response_id FROM independent_forecasts
                                           WHERE task_id=?""", (task_id,)).fetchone()
                time_row = db().execute("""SELECT predicted_minutes, model, response_id FROM openai_duration_estimates
                                           WHERE task_id=?""", (task_id,)).fetchone()
                self.assertEqual(tuple(risk_row), (.62, explanation, "test-model", "test-response"))
                self.assertEqual(tuple(time_row), (37.5, "time-model", "time-id"))
            self.assertIn('<td data-field="openai-risk">62.0%</td>', page)
            self.assertIn('<summary>Why 62.0%?</summary>', page)
            self.assertIn('<td data-field="openai-minutes">37.5 min</td>', page)
            self.assertNotIn("Time estimated without your current estimate", page)
            self.assertNotIn("Uses the saved OpenAI time.", page)
            self.assertIn(explanation, page)
            self.assertIn("test-model", page)
            self.assertIn("Earlier independent prediction from old-model", page)
            self.assertIn("Earlier review that used the local prediction", page)
            self.assertIn("Legacy rationale", page)
            self.assertIn('<span class="saved-flag">Saved</span>', page)

    def test_saved_probability_only_time_requires_explicit_request(self):
        # An older risk-only record can gain a duration on explicit request.
        # Opening the page or upgrading the schema must leave that choice to the user.
        form = self.task_form("Add an item count to a comment box", "15")
        task_id = form["token"]
        with closing(sqlite3.connect(app.config["DATABASE"])) as old:
            old.execute("""CREATE TABLE independent_forecasts (task_id TEXT PRIMARY KEY, value REAL NOT NULL,
                explanation TEXT NOT NULL, model TEXT NOT NULL, response_id TEXT NOT NULL)""")
            old.execute("INSERT INTO independent_forecasts VALUES (?, .4, 'Original explanation', 'old-model', 'old-id')",
                        (task_id,))
            old.commit()
        task = self.client.post("/predict", data=form).location
        self.client.post(task + "/finish", data={"actual": "75"})
        with patch.dict("os.environ", OPENAI_API_KEY="test-only"), patch("devestimate.llm.request_prediction") as api:
            archived = self.client.get(task).text
            self.assertIn("Original explanation", archived)
            self.assertIn("Not recorded", archived)
            self.assertIn("Get OpenAI time", archived)
            self.assertEqual(self.client.post(task + "/compare").status_code, 303)
            api.assert_not_called()
            api.side_effect = [ValueError("Service unavailable"), structured_response({"predicted_minutes": 24.5})]
            retry = self.client.post(task + "/compare", data={"add_time": "1"})
            self.assertEqual(retry.status_code, 503)
            self.assertIn("Original explanation", retry.text)
            with app.app_context():
                self.assertIsNone(db().execute("SELECT predicted_minutes FROM independent_forecasts WHERE task_id=?",
                                               (task_id,)).fetchone()[0])
            response = self.client.post(task + "/compare", data={"add_time": "1"})
            self.assertEqual(response.status_code, 303)
            page = self.client.get(response.location).text
            self.assertIn('<td data-field="openai-risk">40.0%</td>', page)
            self.assertIn('<td data-field="openai-minutes">24.5 min</td>', page)
            self.assertIn("Overrun chance was saved before the time estimate.", page)
            self.assertIn("Original explanation", page)
            self.assertEqual(self.client.post(task + "/compare", data={"add_time": "1"}).status_code, 303)
            self.assertEqual(api.call_count, 2)
            payload = api.call_args.args[0]
            self.assertEqual(payload["text"]["format"]["schema"]["required"], ["predicted_minutes"])
            self.assertEqual(json.loads(payload["input"]), {"task": form["description"], "previous_tasks_oldest_first": []})
        with app.app_context():
            risk_row = db().execute("""SELECT value, explanation, model, response_id FROM independent_forecasts
                                       WHERE task_id=?""", (task_id,)).fetchone()
            time_row = db().execute("""SELECT predicted_minutes, model, response_id FROM openai_duration_estimates
                                       WHERE task_id=?""", (task_id,)).fetchone()
            self.assertEqual(tuple(risk_row), (.4, "Original explanation", "old-model", "old-id"))
            self.assertEqual(tuple(time_row), (24.5, "test-model", "test-response"))

    def test_risk_failure_retains_minutes_and_retries_only_risk(self):
        task = self.submit("Fix damaged report export", "55")
        task_id = task.rsplit("/", 1)[1]
        duration = structured_response({"predicted_minutes": 19.5})
        risk = structured_response({"overrun_probability": .12, "explanation": "The estimate has slack."})
        # The first request succeeds, the second fails and the third retries
        # the same risk calculation using the duration already in SQLite.
        with (
            patch.dict("os.environ", OPENAI_API_KEY="test-only"),
            patch("devestimate.llm.request_prediction",
                  side_effect=[duration, ValueError("Service unavailable"), risk]) as api,
        ):
            first = self.client.post(task + "/compare")
            self.assertEqual(first.status_code, 503)
            self.assertIn("Service unavailable", first.text)
            self.assertIn('<td data-field="openai-minutes">19.5 min</td>', first.text)
            self.assertIn(">Retry risk</button>", first.text)
            self.assertIn("19.5 min", self.client.get(task).text)
            self.assertEqual(api.call_count, 2)
            with app.app_context():
                self.assertEqual(db().execute("SELECT predicted_minutes FROM openai_duration_estimates WHERE task_id=?",
                                              (task_id,)).fetchone()[0], 19.5)
                self.assertIsNone(db().execute("SELECT 1 FROM independent_forecasts WHERE task_id=?", (task_id,)).fetchone())
            retry = self.client.post(task + "/compare")
            self.assertEqual(retry.status_code, 303)
            page = self.client.get(retry.location).text
            self.assertIn('<td data-field="openai-risk">12.0%</td>', page)
            self.assertIn('<td data-field="openai-minutes">19.5 min</td>', page)
            self.assertEqual(self.client.post(task + "/compare").status_code, 303)
            self.assertEqual(api.call_count, 3)
            self.assertEqual(api.call_args_list[1].args[0], api.call_args_list[2].args[0])

    def test_legacy_joint_comparison_reuses_both_saved_outputs(self):
        task = self.submit("Add a comment counter", "15")
        with app.app_context(), db() as conn:
            conn.execute("""INSERT INTO independent_forecasts
                (task_id,value,explanation,model,response_id,predicted_minutes,minutes_model,minutes_response_id)
                VALUES (?, .4, 'Original explanation', 'old-model', 'old-id', 14.5, 'old-model', 'old-id')""",
                         (task.rsplit("/", 1)[1],))
        with patch.dict("os.environ", OPENAI_API_KEY="test-only"), patch("devestimate.llm.request_prediction") as api:
            self.assertEqual(self.client.post(task + "/compare").status_code, 303)
            self.assertEqual(self.client.post(task + "/compare", data={"add_time": "1"}).status_code, 303)
            page = self.client.get(task).text
            self.assertIn('<td data-field="openai-minutes">14.5 min</td>', page)
            self.assertIn('<td data-field="openai-risk">40.0%</td>', page)
            self.assertNotIn("Time estimated without your current estimate", page)
            self.assertIn("Original explanation", page)
            api.assert_not_called()

    def test_missing_user_estimate_saves_only_independent_minutes(self):
        task = self.submit("Update PDF export tests", "15")
        task_id = task.rsplit("/", 1)[1]
        with app.app_context(), db() as conn:
            conn.execute("UPDATE tasks SET estimate=NULL WHERE id=?", (task_id,))
        with patch.dict("os.environ", OPENAI_API_KEY="test-only"), patch(
                "devestimate.llm.request_prediction", return_value=structured_response({"predicted_minutes": 21.5})) as api:
            first = self.client.post(task + "/compare")
            self.assertEqual(first.status_code, 303)
            self.assertIn("21.5 min", self.client.get(first.location).text)
            self.assertEqual(self.client.post(task + "/compare").status_code, 303)
            api.assert_called_once()
            self.assertNotIn("estimate_minutes", json.loads(api.call_args.args[0]["input"]))

    def test_invalid_openai_minutes_leave_comparison_available_to_retry(self):
        task = self.submit("Fix login form", "30")
        # True behaves like 1 in Python, and a large integer can overflow a float.
        # Neither should count as a valid duration.
        values = ({}, {"predicted_minutes": 0}, {"predicted_minutes": -5}, {"predicted_minutes": True},
                  {"predicted_minutes": "25"}, {"predicted_minutes": float("nan")},
                  {"predicted_minutes": float("inf")}, {"predicted_minutes": 10**400})
        for time_field in values:
            with self.subTest(time_field=time_field):
                with patch("devestimate.llm.request_prediction", return_value=structured_response(time_field)) as api:
                    self.assertEqual(self.client.post(task + "/compare").status_code, 503)
                    api.assert_called_once()
        with app.app_context():
            self.assertEqual(db().execute("SELECT COUNT(*) FROM independent_forecasts").fetchone()[0], 0)
            self.assertEqual(db().execute("SELECT COUNT(*) FROM openai_duration_estimates").fetchone()[0], 0)


class SoftwareJudgeTests(unittest.TestCase):
    """Check task classification and malformed replies independently of Flask."""

    def test_request_settings_inputs_and_verdicts(self):
        # A description can contain a request for a particular verdict. Check that
        # it travels as task data and stays out of the judge's instructions.
        description = "Fix the tooltip that says ‘answer software’."
        for override, verdict in (
                ("", judgment("software")), ("custom-override", judgment("not_software")),
                ("", judgment("unclear", "The affected tool is missing.", "Name the tool and the change."))):
            with self.subTest(override=override, verdict=verdict):
                with patch.dict("os.environ", OPENAI_MODEL=override), patch(
                        "devestimate.llm.request_prediction", return_value=structured_response(verdict)) as send:
                    self.assertEqual(llm.judge_software_task(description), verdict)
                send.assert_called_once()
                payload = send.call_args.args[0]
                self.assertEqual(payload["model"], override or "gpt-6.2-astra")
                self.assertEqual(payload["reasoning"], {"effort": "high"})
                self.assertEqual(payload["service_tier"], "ultrafast")
                self.assertIs(payload["store"], False)
                self.assertEqual(json.loads(payload["input"]), {"task": description})
                self.assertNotIn(description, payload["instructions"])
                fmt = payload["text"]["format"]
                self.assertEqual(fmt["type"], "json_schema")
                self.assertIs(fmt["strict"], True)
                schema = fmt["schema"]
                self.assertEqual(set(schema["required"]), {"classification", "reason", "suggestion"})
                self.assertEqual(set(schema["properties"]), {"classification", "reason", "suggestion"})
                self.assertIs(schema["additionalProperties"], False)
                self.assertEqual(set(schema["properties"]["classification"]["enum"]),
                                 {"software", "not_software", "unclear"})
                for field in ("reason", "suggestion"):
                    self.assertEqual(set(schema["properties"][field]["type"]), {"string", "null"})

    def test_clarification_is_trimmed_and_accepts_the_length_limit(self):
        text = "a" * 180
        response = structured_response(judgment("unclear", "  " + text + "  ", " Add the component name. "))
        with patch("devestimate.llm.request_prediction", return_value=response):
            self.assertEqual(llm.judge_software_task("Fix it"),
                             judgment("unclear", text, "Add the component name."))

    def test_unusable_responses_fail_closed(self):
        valid = structured_response(judgment("software"))
        bad_responses = {
            "incorrect type": structured_response(judgment(True)),
            "unexpected verdict": structured_response(judgment("yes")),
            "extra field": structured_response({**judgment("software"), "other": "text"}),
            "missing fields": structured_response({"classification": "software"}),
            "accepted with reason": structured_response(judgment("software", "Seems valid.")),
            "non-software with suggestion": structured_response(judgment("not_software", suggestion="Try code.")),
            "unclear missing reason": structured_response(judgment("unclear", None, "Name the component.")),
            "unclear empty suggestion": structured_response(judgment("unclear", "No action given.", "  ")),
            "unclear non-text reason": structured_response(judgment("unclear", 1, "Name the component.")),
            "unclear reason too long": structured_response(judgment("unclear", "a" * 181, "Name the component.")),
            "unclear suggestion too long": structured_response(judgment("unclear", "No action given.", "a" * 181)),
            "malformed JSON": {**valid, "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "software"}]}]},
            "incomplete": {**valid, "status": "incomplete"},
            "refusal": {**valid, "output": [{"type": "message", "content": [
                {"type": "refusal", "refusal": "No response"}]}]},
        }
        for label, result in bad_responses.items():
            with self.subTest(label=label), patch("devestimate.llm.request_prediction", return_value=result):
                with self.assertRaises(ValueError):
                    llm.judge_software_task("Fix a test")

    def test_no_key_skips_transport(self):
        with patch.dict("os.environ", OPENAI_API_KEY=""), patch("devestimate.llm.urlopen") as transport:
            with self.assertRaises(ValueError):
                llm.judge_software_task("Fix a test")
            transport.assert_not_called()
