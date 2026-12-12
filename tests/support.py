"""Shared Flask test setup and sample responses for the OpenAI client."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app


def judgment(classification, reason=None, suggestion=None):
    """Build the three fields the app expects after parsing a task check."""
    return {"classification": classification, "reason": reason, "suggestion": suggestion}


def structured_response(output):
    """Wrap a JSON answer in the message format the OpenAI parser reads."""
    return {
        "status": "completed",
        "id": "test-response",
        "model": "test-model",
        "output": [{
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": json.dumps(output)}],
        }],
    }


class AppTestCase(unittest.TestCase):
    """Exercise Flask routes with a fresh SQLite database for each test."""

    def setUp(self):
        """Allow software tasks by default and fail on any unexpected OpenAI call."""
        # enterContext restores the config and patches even when an assertion fails.
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(app.config, DATABASE=Path(directory) / "tasks.db", TESTING=True))
        self.enterContext(patch.dict("os.environ", OPENAI_API_KEY=""))
        self.enterContext(patch("devestimate.llm.urlopen", side_effect=AssertionError("Unexpected OpenAI request")))
        self.judge = self.enterContext(patch("app.judge_software_task", return_value=judgment("software")))
        self.client = app.test_client()

    def task_form(self, description, estimate):
        """Build form data with a fresh submission token from the home page."""
        home = self.client.get("/").text
        token = re.search(r'name="token" value="([a-f0-9]+)"', home)[1]
        return dict(description=description, estimate=estimate, token=token)

    def submit(self, description, estimate):
        """Submit twice with one token and return the shared result URL."""
        form = self.task_form(description, estimate)
        response = self.client.post("/predict", data=form)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.client.post("/predict", data=form).location, response.location)
        return response.location
