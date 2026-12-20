"""API status badge: health check reduction and the HTML it renders."""

import httpx

from sudohire_ui.api_client import SudohireApiClient
from sudohire_ui.health import SLOW_MS, badge_html, check_health


def make_client(handler) -> SudohireApiClient:
    return SudohireApiClient("http://api.test/", transport=httpx.MockTransport(handler))


def healthy(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/api/v1/health"
    assert "Authorization" not in request.headers
    return httpx.Response(200, json={"success": True, "status": "healthy", "service": "sudohire"})


def fixed_clock(*readings):
    values = iter(readings)
    return lambda: next(values)


def test_healthy_api_is_up_with_latency():
    status = check_health(make_client(healthy), clock=fixed_clock(10.0, 10.042))
    assert (status.state, status.status_code, status.latency_ms) == ("up", 200, 42)
    html = badge_html(status)
    assert "API 200 OK" in html
    assert "42 ms" in html
    assert "#16a34a" in html  # green
    assert "sh-dot live" in html  # pulsing


def test_slow_api_is_amber():
    status = check_health(make_client(healthy), clock=fixed_clock(0.0, (SLOW_MS + 1) / 1000))
    assert status.state == "slow"
    assert "#d97706" in badge_html(status)


def test_unreachable_api_is_red_and_still():
    def unreachable(request):
        raise httpx.ConnectError("boom", request=request)

    status = check_health(make_client(unreachable))
    assert (status.state, status.status_code) == ("down", None)
    html = badge_html(status)
    assert "API unreachable" in html
    assert "#dc2626" in html
    assert "sh-dot live" not in html


def test_timeout_is_down():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    assert check_health(make_client(slow)).label == "not answering"


def test_error_status_is_shown():
    status = check_health(make_client(lambda r: httpx.Response(503, json={"error": "X"})))
    assert (status.state, status.status_code, status.label) == ("down", 503, "HTTP 503")


def test_unhealthy_body_is_down():
    status = check_health(make_client(lambda r: httpx.Response(200, json={"status": "degraded"})))
    assert (status.state, status.label) == ("down", "unhealthy")


def test_badge_never_renders_api_text():
    def hostile(request):
        return httpx.Response(500, json={"error": "<script>", "message": "<img onerror=x>"})

    html = badge_html(check_health(make_client(hostile)))
    assert "<script>" not in html
    assert "<img" not in html
