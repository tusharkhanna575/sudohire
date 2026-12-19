"""A scripted, offline AIProvider for tests and local development.

It sends nothing over the network. Each call returns the next scripted
reply; a scripted exception is raised instead, which is how tests simulate
timeouts, throttling and auth failures. A callable reply receives the
request, so a test can answer based on the prompt.
"""

from collections import deque
from collections.abc import Callable, Iterable

from providers.base import AIProvider, GenerationRequest, GenerationResponse, TokenUsage

Reply = str | BaseException | Callable[[GenerationRequest], str]


class FakeProvider(AIProvider):
    """Returns scripted replies in order; repeats the last one when the script runs out."""

    name = "fake"

    def __init__(self, replies: Iterable[Reply] = ("{}",), *, model: str = "fake-model"):
        self.model = model
        self._replies: deque[Reply] = deque(replies)
        if not self._replies:
            raise ValueError("FakeProvider needs at least one scripted reply")
        self.calls: list[GenerationRequest] = []

    def _generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        reply = self._replies.popleft() if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, BaseException):
            raise reply
        text = reply(request) if callable(reply) else reply
        return GenerationResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=TokenUsage(input_tokens=len(request.user) // 4, output_tokens=len(text) // 4),
            finish_reason="stop",
        )
