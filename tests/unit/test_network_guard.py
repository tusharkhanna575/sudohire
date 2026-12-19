"""The test-suite network guard: real hosts are refused, loopback is not."""

import os
import socket

import httpx
import pytest
from network_guard import NetworkAccessError


def test_dns_lookup_refused():
    with pytest.raises(NetworkAccessError):
        socket.getaddrinfo("example.com", 443)


def test_connection_to_public_address_refused():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(NetworkAccessError):
            sock.connect(("93.184.215.14", 443))
        with pytest.raises(NetworkAccessError):
            sock.connect_ex(("93.184.215.14", 443))


def test_http_client_cannot_escape():
    with pytest.raises((NetworkAccessError, httpx.ConnectError)):
        httpx.get("https://oauth2.googleapis.com/tokeninfo", timeout=1)


def test_loopback_allowed():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=1):
            pass


def test_aws_credentials_are_fake_and_metadata_lookup_is_off():
    assert os.environ["AWS_ACCESS_KEY_ID"] == "testing"
    assert os.environ["AWS_EC2_METADATA_DISABLED"] == "true"
    assert "AWS_PROFILE" not in os.environ
