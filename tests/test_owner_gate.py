"""
Tests for the owner-only gate on the guided-upload page (Dec 2026): the public
Streamlit Cloud site must not show "Add a New Pair" to anyone who just opens the
URL -- only the project owner, after typing the configured password, for that
browser session.
"""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

SECRETS_PATH = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"
GUIDED_LABEL = "➕ Add a New Pair (Guided Upload)"


def _password_input(at):
    return [w for w in at.sidebar.text_input if "password" in (w.label or "").lower()][0]


class TestGuidedUploadHiddenByDefault(unittest.TestCase):
    """No secrets.toml at all (the normal state of this repo -- it's gitignored
    and absent until an owner configures one)."""

    def setUp(self):
        self.assertFalse(SECRETS_PATH.exists(), "a real secrets.toml must not exist in the repo")

    def test_guided_upload_not_offered_without_a_configured_password(self):
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
        at.run()
        self.assertEqual(at.exception, [])
        options = at.sidebar.selectbox[0].options
        self.assertNotIn(GUIDED_LABEL, options)


class TestGuidedUploadOwnerGate(unittest.TestCase):
    """With a password configured, it unlocks only after the correct one is typed."""

    def setUp(self):
        SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SECRETS_PATH.write_text('guided_upload_password = "test-owner-pw-123"\n', encoding="utf-8")
        self.addCleanup(lambda: SECRETS_PATH.unlink(missing_ok=True))

    def test_wrong_password_keeps_it_hidden(self):
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
        at.run()
        _password_input(at).set_value("not-the-password").run()
        self.assertEqual(at.exception, [])
        self.assertNotIn(GUIDED_LABEL, at.sidebar.selectbox[0].options)

    def test_correct_password_unlocks_it_for_the_session(self):
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
        at.run()
        _password_input(at).set_value("test-owner-pw-123").run()
        self.assertEqual(at.exception, [])
        self.assertTrue(at.session_state.get("owner_authenticated"))
        self.assertIn(GUIDED_LABEL, at.sidebar.selectbox[0].options)

    def test_unlocked_session_can_open_the_page_without_error(self):
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
        at.run()
        _password_input(at).set_value("test-owner-pw-123").run()
        at.sidebar.selectbox[0].set_value(GUIDED_LABEL).run()
        self.assertEqual(at.exception, [])


if __name__ == "__main__":
    unittest.main()
