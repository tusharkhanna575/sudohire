"""core.secrets: SSM SecureString secrets are loaded into the environment, never logged."""

import logging

import boto3
import pytest
from botocore.stub import Stubber

from core.secrets import load_ssm_secrets

PREFIX = "/sudohire/dev"
CLIENT_SECRET_PARAM = f"{PREFIX}/google-oauth-client-secret"
STATE_SECRET_PARAM = f"{PREFIX}/oauth-state-secret"


@pytest.fixture
def ssm():
    client = boto3.client("ssm", region_name="us-east-1")
    with Stubber(client) as stubber:
        yield client, stubber


def _param(name, value):
    return {"Name": name, "Type": "SecureString", "Value": value, "Version": 1}


def test_does_nothing_without_prefix():
    env = {}
    assert load_ssm_secrets(env, client=object()) == {}
    assert env == {}


def test_loads_both_secrets(ssm):
    client, stubber = ssm
    stubber.add_response(
        "get_parameters",
        {
            "Parameters": [
                _param(CLIENT_SECRET_PARAM, "client-secret-value"),
                _param(STATE_SECRET_PARAM, "s" * 48),
            ],
        },
        {"Names": [CLIENT_SECRET_PARAM, STATE_SECRET_PARAM], "WithDecryption": True},
    )
    env = {"SSM_SECRETS_PREFIX": PREFIX + "/"}  # trailing slash is tolerated

    status = load_ssm_secrets(env, client=client)

    assert env["GOOGLE_OAUTH_CLIENT_SECRET"] == "client-secret-value"
    assert env["OAUTH_STATE_SECRET"] == "s" * 48
    assert status == {"GOOGLE_OAUTH_CLIENT_SECRET": "loaded", "OAUTH_STATE_SECRET": "loaded"}
    stubber.assert_no_pending_responses()


def test_preset_variables_win_and_are_not_fetched(ssm):
    client, stubber = ssm
    stubber.add_response(
        "get_parameters",
        {"Parameters": [_param(STATE_SECRET_PARAM, "s" * 48)]},
        {"Names": [STATE_SECRET_PARAM], "WithDecryption": True},
    )
    env = {"SSM_SECRETS_PREFIX": PREFIX, "GOOGLE_OAUTH_CLIENT_SECRET": "from-env"}

    status = load_ssm_secrets(env, client=client)

    assert env["GOOGLE_OAUTH_CLIENT_SECRET"] == "from-env"
    assert status["GOOGLE_OAUTH_CLIENT_SECRET"] == "preset"
    assert status["OAUTH_STATE_SECRET"] == "loaded"


def test_missing_parameter_is_reported_by_name_only(ssm, caplog):
    client, stubber = ssm
    stubber.add_response(
        "get_parameters",
        {
            "Parameters": [_param(CLIENT_SECRET_PARAM, "client-secret-value")],
            "InvalidParameters": [STATE_SECRET_PARAM],
        },
    )
    env = {"SSM_SECRETS_PREFIX": PREFIX}

    with caplog.at_level(logging.WARNING):
        status = load_ssm_secrets(env, client=client)

    assert status["OAUTH_STATE_SECRET"] == "missing"
    assert "OAUTH_STATE_SECRET" not in env
    assert STATE_SECRET_PARAM in caplog.text
    assert "client-secret-value" not in caplog.text


def test_ssm_failure_does_not_crash_or_leak(ssm, caplog):
    client, stubber = ssm
    stubber.add_client_error(
        "get_parameters",
        service_error_code="AccessDeniedException",
        service_message="User arn:aws:sts::123:assumed-role/x is not authorized",
    )
    env = {"SSM_SECRETS_PREFIX": PREFIX}

    with caplog.at_level(logging.ERROR):
        status = load_ssm_secrets(env, client=client)

    assert set(status.values()) == {"missing"}
    assert "Could not read secrets" in caplog.text
    assert "assumed-role" not in caplog.text
