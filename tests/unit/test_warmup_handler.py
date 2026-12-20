"""warmup_handler: the Lambda entry point for the Bedrock warm-up."""

import pytest
from analysis_fakes import fast_settings

import warmup_handler
from providers.fake import FakeProvider


@pytest.fixture
def provider(monkeypatch):
    fake = FakeProvider(["{}"])
    monkeypatch.setattr(warmup_handler, "build_bedrock", lambda context: fake)
    return fake


def test_warms_with_structured_output(monkeypatch, provider):
    monkeypatch.setattr(warmup_handler, "get_settings", lambda: fast_settings())
    result = warmup_handler.handler({}, None)
    assert result["ok"] is True
    assert len(result["outcomes"]) == len(provider.calls) == 4


def test_skips_when_structured_output_is_off(monkeypatch, provider):
    monkeypatch.setattr(
        warmup_handler, "get_settings", lambda: fast_settings(bedrock_structured_output=False)
    )
    result = warmup_handler.handler({}, None)
    assert result["ok"] is True and result["outcomes"] == {}
    assert provider.calls == []
