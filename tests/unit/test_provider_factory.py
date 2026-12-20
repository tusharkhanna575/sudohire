import pytest
from pydantic import ValidationError

from core.config import Settings
from providers import (
    ProviderAuthError,
    ProviderContext,
    ProviderFactory,
    ProviderName,
    UnsupportedProviderError,
    VertexCredentials,
    get_provider_factory,
)
from providers.factory import parse_provider_name
from providers.fake import FakeProvider

TOKEN = "ya29.super-secret-token"


@pytest.fixture
def creds():
    return VertexCredentials(access_token=TOKEN, project_id="my-gcp-project")


@pytest.fixture
def seen():
    return {}


@pytest.fixture
def factory(seen):
    def build(name):
        def builder(ctx: ProviderContext):
            seen[name] = ctx
            return FakeProvider(model=name)

        return builder

    return ProviderFactory(
        {ProviderName.VERTEX_AI: build("vertex"), ProviderName.BEDROCK: build("bedrock")},
        settings=Settings(),
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("vertex_ai", ProviderName.VERTEX_AI),
        (" Bedrock ", ProviderName.BEDROCK),
        (ProviderName.BEDROCK, ProviderName.BEDROCK),
    ],
)
def test_parse_provider_name(raw, expected):
    assert parse_provider_name(raw) is expected


@pytest.mark.parametrize("raw", ["openai", "", "fake", "vertex"])
def test_unknown_provider_rejected(raw):
    with pytest.raises(UnsupportedProviderError, match="vertex_ai, bedrock") as info:
        parse_provider_name(raw)
    assert info.value.http_status == 400


def test_selects_vertex_with_user_credentials(factory, seen, creds):
    provider = factory.create("vertex_ai", vertex_credentials=creds)
    assert provider.model == "vertex"
    assert seen["vertex"].vertex_credentials is creds


def test_vertex_without_credentials_is_auth_error(factory, seen):
    with pytest.raises(ProviderAuthError) as info:
        factory.create(ProviderName.VERTEX_AI)
    assert info.value.provider == "vertex_ai"
    assert info.value.http_status == 401
    assert "vertex" not in seen


def test_bedrock_never_receives_user_token(factory, seen, creds):
    provider = factory.create("bedrock", vertex_credentials=creds)
    assert provider.model == "bedrock"
    assert seen["bedrock"].vertex_credentials is None


def test_each_call_builds_a_new_instance(factory, creds):
    a = factory.create("vertex_ai", vertex_credentials=creds)
    b = factory.create("vertex_ai", vertex_credentials=creds)
    assert a is not b


def test_unregistered_provider_is_unsupported(creds):
    factory = ProviderFactory({ProviderName.BEDROCK: lambda ctx: FakeProvider()}, Settings())
    assert factory.available() == [ProviderName.BEDROCK]
    with pytest.raises(UnsupportedProviderError, match="not available yet"):
        factory.create("vertex_ai", vertex_credentials=creds)


def test_default_factory_has_vertex_and_bedrock():
    factory = get_provider_factory()
    assert factory.available() == [ProviderName.VERTEX_AI, ProviderName.BEDROCK]


def test_credentials_hide_token(creds):
    for rendered in (repr(creds), str(creds), creds.model_dump_json()):
        assert TOKEN not in rendered
    assert creds.access_token.get_secret_value() == TOKEN


@pytest.mark.parametrize(
    "kwargs",
    [
        {"access_token": "", "project_id": "my-gcp-project"},
        {"access_token": "has space", "project_id": "my-gcp-project"},
        {"access_token": TOKEN, "project_id": "Bad_Project"},
        {"access_token": TOKEN, "project_id": "short"},
        {"access_token": TOKEN, "project_id": "my-gcp-project", "location": "../etc"},
    ],
)
def test_credentials_validation(kwargs):
    with pytest.raises(ValidationError) as info:
        VertexCredentials(**kwargs)
    assert TOKEN not in str(info.value)


def test_credentials_are_immutable(creds):
    with pytest.raises(ValidationError):
        creds.project_id = "other-project"


def test_disabled_provider_is_refused_before_building(seen, creds):
    def builder(ctx):
        seen["built"] = True
        return FakeProvider()

    factory = ProviderFactory(
        {ProviderName.VERTEX_AI: builder, ProviderName.BEDROCK: builder},
        Settings(_env_file=None, enabled_providers="vertex_ai"),
    )
    assert factory.available() == [ProviderName.VERTEX_AI]
    with pytest.raises(UnsupportedProviderError) as caught:
        factory.create("bedrock")
    assert caught.value.code == "PROVIDER_DISABLED"
    assert caught.value.http_status == 403
    assert "built" not in seen
    factory.create("vertex_ai", vertex_credentials=creds)
    assert seen["built"]
