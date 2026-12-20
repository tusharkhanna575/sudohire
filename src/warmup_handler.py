"""AWS Lambda entry point for the Bedrock warm-up (infra/template.yaml, WarmupFunction).

Invoked directly after a deploy (``aws lambda invoke``) and by an EventBridge
schedule. The event is ignored. Returns a summary with one outcome per schema
and no content, for example:

    {"ok": true, "outcomes": {"resume_extraction": "warmed", ...}}

A failed warm-up is reported, not raised: raising would make EventBridge
retry, and the next scheduled run tries again anyway.
"""

from typing import Any

from core.config import get_settings
from core.logging import setup_logging
from providers.factory import ProviderContext, build_bedrock
from services.bedrock_warmup import warm_bedrock_schemas

setup_logging()


def handler(event: Any, context: Any) -> dict:  # pylint: disable=unused-argument
    """Warm every analysis schema once and return the per-schema outcomes."""
    settings = get_settings()
    if not settings.bedrock_structured_output:
        return {"ok": True, "outcomes": {}, "skipped": "BEDROCK_STRUCTURED_OUTPUT is false"}
    provider = build_bedrock(ProviderContext(settings))
    return warm_bedrock_schemas(provider, settings.bedrock_read_timeout_seconds).as_dict()
