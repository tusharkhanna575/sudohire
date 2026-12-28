import pytest

from sudohire_ui.sign_in import (
    COOKIE_LIMIT,
    MISSING_ACCESS_MESSAGES,
    NOT_EXPOSED,
    OLD_SIGN_IN,
    missing_access_reason,
)


@pytest.mark.parametrize(
    ("expose_tokens", "signed_in_at", "changed_at", "reason"),
    [
        ("id", 200, 100, NOT_EXPOSED),
        (None, 200, 100, NOT_EXPOSED),
        (["id", "access"], 100, 200, OLD_SIGN_IN),
        (["id", "access"], 200, 100, COOKIE_LIMIT),
        (["id", "access"], None, 100, OLD_SIGN_IN),
        (["id", "access"], 200, None, OLD_SIGN_IN),
    ],
)
def test_missing_access_reason(expose_tokens, signed_in_at, changed_at, reason):
    assert missing_access_reason(expose_tokens, signed_in_at, changed_at) == reason
    assert reason in MISSING_ACCESS_MESSAGES
