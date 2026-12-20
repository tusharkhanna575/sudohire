"""Keep a developer's local .env files out of the test run.

Imported first by tests/conftest.py, before anything builds Settings or
imports the app. Without it, ``Settings()`` reads ``.env`` from the working
directory, so a copied ``.env.example`` (for example DEBUG=true, which turns
the JSON 500 envelope into an HTML traceback) changes test results. Tests set
every value they need explicitly; the network guard already pins AWS and
proxy variables.

The Streamlit app calls ``load_dotenv(frontend/.env)`` when AppTest runs it,
which would leak values into ``os.environ`` for every later test, so that call
is made a no-op too.
"""

import dotenv

from core.config import Settings, get_settings

Settings.model_config["env_file"] = None
get_settings.cache_clear()


def _no_dotenv(*args, **kwargs) -> bool:
    return False


dotenv.load_dotenv = _no_dotenv
