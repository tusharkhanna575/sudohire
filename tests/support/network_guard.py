"""Fail any test that tries to reach the network.

Every vendor API is faked (httpx.MockTransport, botocore Stubber, FakeGoogle,
FakeProvider), so a real connection means a fake was bypassed. Loopback and
Unix sockets stay allowed: asyncio and Starlette's TestClient use them
in-process.

AWS settings are pinned to fake, local values while tests run. Without
credentials, boto3 asks the EC2 metadata endpoint (169.254.169.254) for some;
with a developer's real ones, a test could act as them.

Proxy variables are cleared while tests run. A proxy usually listens on
loopback, so with HTTPS_PROXY set a client would reach the internet through
an allowed local connection and slip past the guard.
"""

import os
import socket

_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_FAKE_AWS_ENV = {
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_SESSION_TOKEN": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": os.devnull,
    "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
}
_UNSET_AWS_VARS = ("AWS_PROFILE", "AWS_ROLE_ARN", "AWS_WEB_IDENTITY_TOKEN_FILE")
_saved_env: dict[str, str | None] = {}

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


class NetworkAccessError(RuntimeError):
    """Raised instead of opening a connection to a non-loopback host."""


def _host_of(address) -> str | None:
    if isinstance(address, tuple) and address:
        return str(address[0])
    return None  # AF_UNIX path or bytes


def _is_allowed(host: str | None) -> bool:
    return host is None or host in _LOOPBACK_HOSTS or host.startswith("127.")


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _guarded_connect(self, address):
    if not _is_allowed(_host_of(address)):
        raise NetworkAccessError(f"Tests must not open network connections (to {address!r})")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _is_allowed(_host_of(address)):
        raise NetworkAccessError(f"Tests must not open network connections (to {address!r})")
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    name = host.decode() if isinstance(host, bytes) else host
    if name is not None and not _is_allowed(str(name)):
        raise NetworkAccessError(f"Tests must not resolve network hosts ({name!r})")
    return _real_getaddrinfo(host, *args, **kwargs)


def install() -> None:
    for name in (*_PROXY_VARS, *_UNSET_AWS_VARS, *_FAKE_AWS_ENV):
        _saved_env[name] = os.environ.pop(name, None)
    os.environ.update(_FAKE_AWS_ENV)
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.getaddrinfo = _guarded_getaddrinfo


def uninstall() -> None:
    socket.socket.connect = _real_connect
    socket.socket.connect_ex = _real_connect_ex
    socket.getaddrinfo = _real_getaddrinfo
    for name, value in _saved_env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _saved_env.clear()
