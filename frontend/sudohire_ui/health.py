"""The live API status badge shown at the top of every page.

check_health() pings GET /api/v1/health (public, no token) and reduces the
answer to a HealthStatus. badge_html() turns that into a small pill: a
pulsing green dot for "200 OK", red for anything else. The HTML is built only
from fixed strings and numbers, never from text the API sent, so it is safe
to render with unsafe_allow_html.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime

from sudohire_ui.api_client import ApiError, SudohireApiClient

#: Above this round trip the badge turns amber: the API is up but slow
#: (typically a Lambda cold start).
SLOW_MS = 1500

_LABELS = {
    "TIMEOUT": "not answering",
    "NETWORK_ERROR": "unreachable",
    "BAD_RESPONSE": "bad response",
}


@dataclass(frozen=True)
class HealthStatus:
    state: str  # "up", "slow" or "down"
    status_code: int | None
    latency_ms: int | None
    label: str
    checked_at: datetime


def check_health(api: SudohireApiClient, *, clock=time.perf_counter) -> HealthStatus:
    started = clock()
    now = datetime.now(UTC)
    try:
        body = api.health()
    except ApiError as exc:
        label = _LABELS.get(exc.code, f"HTTP {exc.status}")
        code = exc.status if exc.code not in _LABELS else None
        return HealthStatus("down", code, None, label, now)
    latency_ms = round((clock() - started) * 1000)
    if body.get("status") != "healthy":
        return HealthStatus("down", 200, latency_ms, "unhealthy", now)
    state = "slow" if latency_ms > SLOW_MS else "up"
    return HealthStatus(state, 200, latency_ms, "200 OK", now)


_COLORS = {"up": "#16a34a", "slow": "#d97706", "down": "#dc2626"}

BADGE_CSS = """
<style>
.sh-health{display:flex;justify-content:flex-end;margin-bottom:-2.5rem;position:relative;z-index:1}
.sh-pill{display:inline-flex;align-items:center;gap:.45rem;padding:.2rem .7rem;
  border-radius:999px;font-size:.8rem;font-weight:600;line-height:1.4;
  border:1px solid color-mix(in srgb,var(--sh-c) 35%,transparent);
  background:color-mix(in srgb,var(--sh-c) 10%,transparent);color:var(--sh-c)}
.sh-dot{width:.55rem;height:.55rem;border-radius:50%;background:var(--sh-c);position:relative}
.sh-dot.live::after{content:"";position:absolute;inset:0;border-radius:50%;
  background:var(--sh-c);animation:sh-pulse 1.8s ease-out infinite}
.sh-ms{font-weight:400;opacity:.8}
@keyframes sh-pulse{0%{transform:scale(1);opacity:.7}100%{transform:scale(2.6);opacity:0}}
@media (prefers-reduced-motion:reduce){.sh-dot.live::after{animation:none}}
</style>
"""


def badge_html(status: HealthStatus) -> str:
    color = _COLORS[status.state]
    live = " live" if status.state != "down" else ""
    latency = f' <span class="sh-ms">· {status.latency_ms} ms</span>' if status.latency_ms else ""
    checked = status.checked_at.strftime("%H:%M:%S UTC")
    return (
        f'<div class="sh-health" role="status" aria-live="polite">'
        f'<span class="sh-pill" style="--sh-c:{color}" title="Last checked {checked}">'
        f'<span class="sh-dot{live}"></span>API {_text(status.label)}{latency}</span></div>'
    )


def _text(label: str) -> str:
    # Labels come from this module, but keep the HTML safe if that ever changes.
    return label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
