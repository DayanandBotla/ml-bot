"""Isolate tests from a deployed bot: no .env, no writes to the live logs/ folder."""
import os
import tempfile

os.environ["MLBOT_SKIP_DOTENV"] = "1"
os.environ["BOT_LOGS_DIR"] = tempfile.mkdtemp(prefix="mlbot-test-logs-")
