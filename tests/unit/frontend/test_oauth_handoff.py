"""OAuth redirect handoff between the consent tab and the waiting session."""

import pytest

from sudohire_ui import oauth_handoff
from sudohire_ui.oauth_handoff import OAuthHandoff


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def handoff(clock):
    return OAuthHandoff(clock=clock)


def test_code_is_handed_over_once(handoff):
    handoff.register("state-1", 600)
    assert handoff.take("state-1") is None  # still waiting

    assert handoff.deliver("state-1", code="4/code")
    redirect = handoff.take("state-1")
    assert redirect is not None and redirect.code == "4/code" and redirect.error is None
    assert handoff.take("state-1") is None
    assert "4/code" not in repr(redirect)


def test_unknown_state_is_refused(handoff):
    assert not handoff.deliver("never-registered", code="4/code")
    assert len(handoff) == 0


def test_second_delivery_is_refused(handoff):
    handoff.register("s", 600)
    assert handoff.deliver("s", code="first")
    assert not handoff.deliver("s", code="second")
    assert handoff.take("s").code == "first"


def test_error_is_handed_over(handoff):
    handoff.register("s", 600)
    assert handoff.deliver("s", error="access_denied")
    assert handoff.take("s").error == "access_denied"


def test_needs_exactly_one_of_code_and_error(handoff):
    handoff.register("s", 600)
    assert not handoff.deliver("s")
    assert not handoff.deliver("s", code="c", error="access_denied")


def test_expired_attempt_is_dropped(handoff, clock):
    handoff.register("s", 600)
    clock.now = 601
    assert not handoff.deliver("s", code="late")
    assert not handoff.is_pending("s")


def test_delivered_code_expires_if_never_taken(handoff, clock):
    handoff.register("s", 600)
    handoff.deliver("s", code="c")
    clock.now = 700
    assert handoff.take("s") is None


def test_cancel(handoff):
    handoff.register("s", 600)
    handoff.cancel("s")
    assert not handoff.deliver("s", code="c")


def test_state_is_not_kept_in_clear(handoff):
    handoff.register("raw-state-value", 600)
    assert "raw-state-value" not in handoff._entries


def test_pending_entries_are_capped(handoff, monkeypatch):
    monkeypatch.setattr(oauth_handoff, "MAX_PENDING", 2)
    handoff.register("a", 600)
    handoff.register("b", 600)
    with pytest.raises(RuntimeError):
        handoff.register("c", 600)
