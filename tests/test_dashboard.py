"""Smoke test: the dashboard script runs without errors."""

from pathlib import Path

import pytest

# skip these tests if streamlit is not installed
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_FILE = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_dashboard_loads_without_error(trained_env):
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not app.exception


def test_dashboard_prediction_form(trained_env):
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    # press the Predict button inside the form
    app.button[0].click().run()
    assert not app.exception
    assert any("Probability of yes" in metric.label for metric in app.metric)
