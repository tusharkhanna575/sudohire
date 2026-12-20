"""Load deploy-time secrets from SSM Parameter Store into the environment (Lambda only).

Why this exists: the SAM template must not contain secret values, and a
CloudFormation dynamic reference in a Lambda environment variable would put
the plain value in the function's configuration, where anyone who can read
the function can see it. Instead the operator stores each secret once as an
SSM SecureString under one prefix, and the function reads them at cold start
with an IAM policy limited to that prefix.

    /sudohire/<stage>/google-oauth-client-secret -> GOOGLE_OAUTH_CLIENT_SECRET
    /sudohire/<stage>/oauth-state-secret         -> OAUTH_STATE_SECRET

Rules:

- Runs only when SSM_SECRETS_PREFIX is set (the template sets it). Locally
  nothing happens and .env is used as before.
- A variable that is already set is never overwritten, so a value given in
  the environment wins (useful for tests and local runs).
- A missing parameter is not an error: the feature that needs it already
  answers 503 when it is not configured. Only parameter names are logged,
  never values, and AWS error messages are not logged.
- Must run before core.config.get_settings() is first called, because the
  settings object is cached. lambda_handler.py calls it before importing the app.
"""

import logging
import os
from collections.abc import Mapping, MutableMapping
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

PREFIX_ENV_VAR = "SSM_SECRETS_PREFIX"

#: SSM parameter name (under the prefix) -> environment variable it fills.
SECRET_PARAMETERS: Mapping[str, str] = {
    "google-oauth-client-secret": "GOOGLE_OAUTH_CLIENT_SECRET",
    "oauth-state-secret": "OAUTH_STATE_SECRET",
}


def _ssm_client() -> Any:
    import boto3  # pylint: disable=import-outside-toplevel
    from botocore.config import Config  # pylint: disable=import-outside-toplevel

    config = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 2})
    return boto3.client("ssm", config=config)


def load_ssm_secrets(
    env: MutableMapping[str, str] | None = None, client: Any = None
) -> dict[str, str]:
    """Fill unset secret variables from SSM. Returns {env var: "loaded" | "missing" | "preset"}.

    The returned summary never contains a value.
    """
    env = os.environ if env is None else env
    prefix = env.get(PREFIX_ENV_VAR, "").strip()
    if not prefix:
        return {}
    prefix = "/" + prefix.strip("/") + "/"

    status: dict[str, str] = {}
    wanted: dict[str, str] = {}
    for name, var in SECRET_PARAMETERS.items():
        if env.get(var, "").strip():
            status[var] = "preset"
        else:
            wanted[prefix + name] = var
    if not wanted:
        return status

    try:
        client = client or _ssm_client()
        response = client.get_parameters(Names=list(wanted), WithDecryption=True)
    except (BotoCoreError, ClientError) as exc:
        # Startup must not crash: the routes that need these secrets answer 503.
        logger.error("Could not read secrets from SSM | error=%s", type(exc).__name__)
        return {**status, **{var: "missing" for var in wanted.values()}}

    for parameter in response.get("Parameters", []):
        var = wanted.get(parameter.get("Name", ""))
        value = parameter.get("Value")
        if var and isinstance(value, str) and value.strip():
            env[var] = value
            status[var] = "loaded"
    for name, var in wanted.items():
        if var not in status:
            status[var] = "missing"
            logger.warning("Secret parameter not found | parameter=%s", name)
    return status
